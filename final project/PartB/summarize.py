# 读取 Euler 的计时 CSV，计算分块和 warp softmax 各自带来的加速比。
import argparse  
import csv  
import math 
from pathlib import Path  


def main():  # 整理同一形状下三个版本的测试结果。
    parser = argparse.ArgumentParser(description="整理 B 部分的优化收益")  
    parser.add_argument("input", type=Path)  
    parser.add_argument("output", type=Path)  
    args = parser.parse_args()  
    groups = {}  # 按矩阵形状和参考来源分组
    with args.input.open(newline="", encoding="utf-8") as source:  # 打开真实测量数据。
        for row in csv.DictReader(source):  # 一行对应一个版本的一种测试形状。
            key = (row["nq"], row["nkv"], row["d"], row["reference"])  # 相同输入形状的结果归到一组。
            milliseconds = float(row["min_ms"])  # 分工表规定采用多次重复测量中的最小耗时。
            if not math.isfinite(milliseconds) or milliseconds <= 0:  # 无效或零时间不能计算可靠加速比。
                raise ValueError("计时必须是有限正数，请检查 GPU 测量结果")  # 停止，避免写出误导数据。
            variants = groups.setdefault(key, {})  # 获取当前形状的结果字典。
            if row["variant"] in variants:  # 同一个结果文件中不应重复同一形状和版本。
                raise ValueError("同一形状出现重复版本，请使用一次作业生成的新 CSV")  # 防止不同测试被混合。
            variants[row["variant"]] = milliseconds  # 保存这个版本的耗时。
    fields = ["nq", "nkv", "d", "reference", "naive_ms", "tiled_ms", "tiled_warp_ms", "tiling_speedup", "warp_extra_speedup", "total_speedup"]  # 汇总表各列。
    if not groups:  
        raise ValueError("没有找到任何测试结果")  # 要先成功运行 bench_b。
    with args.output.open("w", newline="", encoding="utf-8") as target:  # 创建汇总表。
        writer = csv.DictWriter(target, fieldnames=fields)  # 按指定列顺序写入。
        writer.writeheader()  # 写出表头。
        for key, variants in groups.items():  # 逐个形状计算优化收益。
            if set(variants) != {"naive", "tiled", "tiled_warp"}:  
                raise ValueError(f"形状 {key} 缺少某个版本的结果")  # 防止只用部分数据比较。
            naive, tiled, warp = (variants[name] for name in ["naive", "tiled", "tiled_warp"])  # 取出三种耗时。
            record = dict(zip(fields[:4], key))  
            record.update(naive_ms=naive, tiled_ms=tiled, tiled_warp_ms=warp)  # 保存原始毫秒数。
            record.update(tiling_speedup=naive / tiled, warp_extra_speedup=tiled / warp, total_speedup=naive / warp)  # 计算逐项和总加速比。
            writer.writerow(record)  
            print(f"Nq={key[0]} Nkv={key[1]} d={key[2]}：分块 {naive/tiled:.3f}x，warp额外 {tiled/warp:.3f}x，总计 {naive/warp:.3f}x")  # 显示真实收益。
    print(f"汇总完成：{args.output}")  


if __name__ == "__main__":  
    main()  
