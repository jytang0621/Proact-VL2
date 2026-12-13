import tqdm
from concurrent.futures import ThreadPoolExecutor


def local_mt(datums: list, func: callable, desc: str = None, num_workers=16):
    """``[func(d) for d in datums]`` on a thread pool, in input order; shows a
    tqdm bar when ``desc`` is given. The first exception cancels the calls
    that have not started and is re-raised."""
    executor = ThreadPoolExecutor(max_workers=num_workers)
    try:
        results = executor.map(func, datums)
        if desc is not None:
            results = tqdm.tqdm(results, total=len(datums), desc=desc)
        return list(results)
    except BaseException:
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    finally:
        executor.shutdown(wait=True)
