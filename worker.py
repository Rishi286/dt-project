import redis, time, json, os, random

REDIS_HOST = os.environ.get("REDIS_HOST", "redis-service")
REDIS_PORT = int(os.environ.get("REDIS_PORT", 6379))
WORKER_ID = os.environ.get("HOSTNAME", "worker-0")
r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)
print(f"[{WORKER_ID}] Connected to Redis at {REDIS_HOST}:{REDIS_PORT}", flush=True)

QUEUES = ["cloud_queue", "edge_queue", "task_queue"]
while True:
    item = r.blpop(random.sample(QUEUES, len(QUEUES)), timeout=5)
    if item is None:
        continue
    _, raw = item
    task = json.loads(raw)
    task_id = task["task_id"]
    cpu_cores = task.get("cpu_cores", task.get("cpu", 1.0))
    deadline = task["deadline"]
    enqueue_time = task["enqueue_time"]

    process_time = cpu_cores * random.uniform(0.8, 1.2) * 0.1
    time.sleep(min(process_time, 1.0))

    finish_time = time.time()
    response_time = finish_time - enqueue_time
    if deadline > 1e9:
        sla_violated = 1 if finish_time > deadline else 0
    else:
        sla_violated = 1 if response_time > deadline else 0

    result = {"task_id": task_id, "worker_id": WORKER_ID,
              "response_time": round(response_time, 3), "deadline": deadline,
              "sla_violated": sla_violated, "cpu_cores": cpu_cores}
    r.rpush("worker_results", json.dumps(result))
    print(f"[{WORKER_ID}] task={task_id} rt={response_time:.2f}s sla={sla_violated}", flush=True)
