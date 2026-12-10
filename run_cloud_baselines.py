import redis
import pandas as pd
import json
import time
import sys

sys.path.insert(0, '.')
from dt_controller.adaptive_dt_controller import AdaptiveDTController, Task

REDIS_HOST = "localhost"
CLOUD_CPU = 100.0
EDGE_CPU = 20.0
DEADLINE = 30.0
N_TASKS = 500

r = redis.Redis(host=REDIS_HOST, port=6379, decode_responses=True)

def load_tasks():
    df = pd.read_csv("batch_task.csv", header=None)
    df.columns = ["job_id","task_id","inst_num","task_type","start_time","status","end_time","plan_cpu"]
    df = df[df["status"] == "Terminated"].head(N_TASKS).reset_index(drop=True)
    return df

def run_policy(policy_name, df):
    r.delete("cloud_queue", "edge_queue", "worker_results")
    stats = {"admitted": 0, "rejected": 0, "cloud": 0, "edge": 0}
    if policy_name == "adaptivedt":
        controller = AdaptiveDTController(cloud_cpu=CLOUD_CPU, cloud_mem=1000.0, edge_cpu=EDGE_CPU, edge_mem=200.0)
        pending = {"cloud": 0, "edge": 0}
        controller.set_pending(pending)
    cloud_used = 0.0
    edge_used = 0.0
    for i, row in df.iterrows():
        cpu = max(0.05, min(4.0, float(row["plan_cpu"]) * 96))
        mem = max(0.1, cpu * 2.0)
        now = time.time()
        deadline = now + DEADLINE
        if policy_name == "threshold":
            decision = "cloud" if cpu > 1.0 else "edge"
        elif policy_name == "greedy":
            decision = "cloud" if (CLOUD_CPU - cloud_used) >= (EDGE_CPU - edge_used) else "edge"
        elif policy_name == "adaptivedt":
            pending["cloud"] = r.llen("cloud_queue")
            pending["edge"] = r.llen("edge_queue")
            controller.set_pending(pending)
            task = Task(task_id=f"task-{i}", cpu_req=cpu, mem_req=mem, duration=cpu*10, deadline=deadline, priority=1, arrival_time=now)
            decision = controller.allocate(task, now)
        if decision == "reject":
            stats["rejected"] += 1
            r.rpush("worker_results", json.dumps({"task_id": f"task-{i}", "decision": "reject", "response_time": 0, "sla_violated": 0, "cpu": cpu, "enqueue_time": now, "tier": "rejected", "worker_id": "none"}))
        else:
            stats["admitted"] += 1
            stats[decision] += 1
            if decision == "cloud": cloud_used = min(cloud_used + cpu, CLOUD_CPU)
            else: edge_used = min(edge_used + cpu, EDGE_CPU)
            r.rpush(f"{decision}_queue", json.dumps({"task_id": f"task-{i}", "cpu": cpu, "duration": min(cpu*2.0, 10.0), "deadline": deadline, "enqueue_time": now, "decision": decision}))
        time.sleep(0.05)
    print(f"[{policy_name}] admitted={stats['admitted']} rejected={stats['rejected']}", flush=True)
    print("Waiting 90s for workers...", flush=True)
    time.sleep(90)
    results = []
    while True:
        item = r.lpop("worker_results")
        if item is None: break
        results.append(json.loads(item))
    if not results:
        print(f"[{policy_name}] No results.", flush=True)
        return {}
    df_res = pd.DataFrame(results)
    completed = len(df_res[df_res['decision'] != 'reject'])
    violations = int(df_res['sla_violated'].sum())
    avg_rt = df_res[df_res['decision'] != 'reject']['response_time'].mean() if completed > 0 else 0
    print(f"\n=== {policy_name.upper()} === admitted={stats['admitted']} rejected={stats['rejected']} completed={completed} SLA_viol={violations} avg_rt={avg_rt:.2f}s")
    df_res.to_csv(f"results_cloud_{policy_name}.csv", index=False)
    return {"policy": policy_name, "admitted": stats['admitted'], "rejected": stats['rejected'], "completed": completed, "sla_violations": violations, "avg_rt": round(avg_rt, 3)}

df = load_tasks()
print(f"Loaded {len(df)} tasks")
summary = []
for policy in ["threshold", "greedy", "adaptivedt"]:
    print(f"\nRunning: {policy}")
    res = run_policy(policy, df)
    if res: summary.append(res)
print("\n=== SUMMARY ===")
print(f"{'Policy':<15} {'Admitted':>10} {'Rejected':>10} {'Completed':>10} {'SLA Viol':>10} {'Avg RT':>10}")
for s in summary:
    print(f"{s['policy']:<15} {s['admitted']:>10} {s['rejected']:>10} {s['completed']:>10} {s['sla_violations']:>10} {s['avg_rt']:>10}")
