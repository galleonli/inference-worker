"""Poll every worker's GetWorkerState every 100 ms; print slow answers."""
import sys, time, grpc
sys.path.insert(0, "/root/inference-worker")
from src.worker.generated import worker_pb2 as pb, worker_pb2_grpc as rpc
stubs = [rpc.WorkerServiceStub(grpc.insecure_channel(f"127.0.0.1:{50061 + i}")) for i in range(4)]
start = time.monotonic(); n = 0; worst = [0.0] * 4
while time.monotonic() - start < float(sys.argv[1]):
    for i, stub in enumerate(stubs):
        t = time.monotonic()
        try:
            s = stub.GetWorkerState(pb.GetWorkerStateRequest(worker_id=f"worker-{i}", expected_worker_session=int(sys.argv[2]), poll_id=f"probe:{n}", gateway_session="probe"), timeout=10)
            d = time.monotonic() - t; worst[i] = max(worst[i], d)
            if d > 0.2: print(f"{time.monotonic()-start:6.1f}s worker-{i} {d*1000:.0f} ms pending={s.pending_prompt_tokens} decoding={s.decoding_count}", flush=True)
        except grpc.RpcError as e:
            print(f"{time.monotonic()-start:6.1f}s worker-{i} error {e.code()}", flush=True)
        n += 1
    time.sleep(0.1)
print("worst ms", [round(w * 1000) for w in worst], flush=True)
