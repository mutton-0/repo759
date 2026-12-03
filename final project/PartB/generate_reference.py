# 用 PyTorch 在 CPU 上生成 Q/K/V 和 fp32 参考输出；只用于验证，不计入 GPU 时间。
import argparse  
from array import array  
import math  
from pathlib import Path  
import sys  
import torch 


def write_tensor(path, tensor):  # 把一个张量按行写入二进制文件。
    values = array("f", tensor.contiguous().reshape(-1).tolist())  # 展平成连续的 float 数组。
    if values.itemsize != 4:  # C++ 读取时要求每个 float 占四个字节。
        raise RuntimeError("当前 Python 的 float 数组不是四字节，不能生成此格式")  # 拒绝不兼容格式。
    if sys.byteorder != "little":  # 非小端机器需要调整字节顺序。
        values.byteswap()  # 把数据转换为小端格式。
    with path.open("wb") as output:  # 创建或覆盖一个二进制文件。
        values.tofile(output)  # 写出所有 float32 数据。


def main():  # 按参数生成一个 attention 测试用例。
    parser = argparse.ArgumentParser(description="生成 PyTorch fp32 attention 参考数据")  # 创建参数说明。
    parser.add_argument("--nq", type=int, required=True)  # query 的行数。
    parser.add_argument("--nkv", type=int, required=True)  # key/value 的行数。
    parser.add_argument("--d", type=int, required=True)  # 每个向量的维度。
    parser.add_argument("--out", type=Path, required=True)  # 参考文件的输出目录。
    parser.add_argument("--mode", choices=["random", "uniform", "large", "demo"], default="random")  # 选择普通或特殊输入。
    args = parser.parse_args()  # 实际读取命令行参数。
    if min(args.nq, args.nkv, args.d) <= 0:  # 三个尺寸都必须为正。
        parser.error("nq、nkv、d 必须为正整数")  # 参数无效时停止。
    torch.set_num_threads(1)  # 参考计算只使用一个 CPU 线程，避免抢占过多资源。
    generator = torch.Generator().manual_seed(759)  # 固定随机种子，方便复现。
    q = torch.rand((args.nq, args.d), generator=generator, dtype=torch.float32) * 2 - 1  # 生成 -1 到 1 的 Q。
    k = torch.rand((args.nkv, args.d), generator=generator, dtype=torch.float32) * 2 - 1  # 生成相同范围的 K。
    v = torch.rand((args.nkv, args.d), generator=generator, dtype=torch.float32) * 2 - 1  # 生成相同范围的 V。
    if args.mode == "uniform":  # 测试分数全零时的均匀 softmax。
        q.zero_()  # Q 全零，因此 QK^T 全零。
    elif args.mode == "large":  # 测试较大的正分数是否稳定。
        q.fill_(1)  # 所有 query 分量设为 1。
        k = (250 + torch.arange(args.nkv, dtype=torch.float32)).unsqueeze(1).expand(-1, args.d).contiguous()  # 每行 key 都取较大数。
    elif args.mode == "demo":  # 生成讲解中 [1,2,3,4] 的小例子。
        if (args.nq, args.nkv, args.d) != (1, 4, 4):  # 小例子的尺寸是固定的。
            parser.error("demo 模式要求 --nq 1 --nkv 4 --d 4")  # 防止输出与尺寸不一致的数据。
        q = torch.ones((1, 4), dtype=torch.float32)  # 四个分量都为 1。
        k = torch.tensor([[1, 0, 1, 0], [1, 1, 1, 1], [1, 2, 1, 2], [2, 2, 2, 2]], dtype=torch.float32)  # 对应四个 key。
        v = torch.eye(4, dtype=torch.float32)  # 单位矩阵让最终 O 等于 softmax 权重。
    with torch.no_grad():  # 参考检查只做前向运算，不需要梯度。
        scores = (q @ k.T) / math.sqrt(args.d)  # 用 PyTorch 计算缩放后的分数。
        probabilities = torch.softmax(scores, dim=1)  # 对每一行计算 softmax。
        output = probabilities @ v  # 用权重组合 V，得到正确输出。
    args.out.mkdir(parents=True, exist_ok=True)  # 创建参考数据目录。
    for name, tensor in [("q", q), ("k", k), ("v", v), ("o", output)]:  # 依次保存三个输入和一个输出。
        write_tensor(args.out / f"{name}.bin", tensor)  # 每个矩阵保存到对应的二进制文件。
    (args.out / "shape.txt").write_text(f"{args.nq} {args.nkv} {args.d}\n", encoding="utf-8")  
    print(f"已生成 PyTorch fp32 参考：{args.out}，模式={args.mode}，torch={torch.__version__}") 


if __name__ == "__main__":  
    main() 
