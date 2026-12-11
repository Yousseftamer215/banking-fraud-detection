import os, json, time
import numpy as np

def run_benchmark(out="artifacts", size=1200, repeats=3):
    result={"workload":"dense matrix multiplication","matrix_size":size,"repeats":repeats}
    try:
        import torch
        def bench(device):
            a=torch.randn(size,size,device=device); b=torch.randn(size,size,device=device)
            if device.startswith("cuda"): torch.cuda.synchronize()
            if device=="mps": torch.mps.synchronize()
            times=[]
            for _ in range(repeats):
                t=time.perf_counter(); c=a@b
                if device.startswith("cuda"): torch.cuda.synchronize()
                if device=="mps": torch.mps.synchronize()
                times.append(time.perf_counter()-t)
            return float(np.median(times))
        result["cpu_seconds"]=bench("cpu")
        if torch.cuda.is_available():
            result["accelerator"]="CUDA GPU"
            result["gpu_seconds"]=bench("cuda")
        elif hasattr(torch.backends,"mps") and torch.backends.mps.is_available():
            result["accelerator"]="Apple MPS GPU"
            result["gpu_seconds"]=bench("mps")
        else:
            result["accelerator"]=None
            result["gpu_seconds"]=None
            result["note"]="No supported CUDA or MPS accelerator detected; GPU comparison unavailable on this machine."
    except Exception as e:
        result.update({"cpu_seconds":None,"gpu_seconds":None,
            "accelerator":None,"note":f"Benchmark unavailable: {e}"})
    if result.get("gpu_seconds"):
        result["speedup_cpu_over_gpu"]=result["cpu_seconds"]/result["gpu_seconds"]
    os.makedirs(out,exist_ok=True)
    with open(f"{out}/cpu_gpu_benchmark.json","w") as f: json.dump(result,f,indent=2)
    return result

if __name__=="__main__":
    print(run_benchmark())
