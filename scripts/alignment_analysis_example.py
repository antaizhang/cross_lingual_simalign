#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SimAlign 对齐算法详细分析与可运行示例
=====================================

本脚本通过逐步拆解 SimAlign 的核心流程，帮助理解跨语言词对齐的实现原理。
包含以下内容：
  1. 模型加载与 Tokenization
  2. 嵌入提取（Embedding Extraction）
  3. 相似度矩阵计算（Cosine Similarity）
  4. 位置扭曲（Positional Distortion）
  5. 五种对齐方法的逐步演示：
     - Forward（前向）
     - Reverse（反向）
     - Intersection / ArgMax（交集）
     - IterMax（迭代最大化）
     - Max Weight Matching（最大权重匹配）
  6. BPE 子词到词级别的映射
  7. 完整对齐结果的可视化打印

运行方式:
    python scripts/alignment_analysis_example.py
"""

import os
import sys
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix

# 确保能导入本地 simalign
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
from simalign import SentenceAligner, EmbeddingLoader

try:
    import networkx as nx
    from networkx.algorithms.bipartite.matrix import from_biadjacency_matrix
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False


def print_header(title):
    """打印分隔标题"""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def print_matrix(matrix, row_labels, col_labels, title="", fmt=".3f"):
    """打印带标签的矩阵"""
    if title:
        print(f"\n{title}")

    # 计算列宽
    col_width = max(max(len(c) for c in col_labels), 7) + 1
    row_label_width = max(len(r) for r in row_labels) + 2

    # 打印列头
    header = " " * row_label_width + "".join(f"{c:>{col_width}}" for c in col_labels)
    print(header)
    print("-" * len(header))

    # 打印行
    for i, row_label in enumerate(row_labels):
        row_str = f"{row_label:<{row_label_width}}"
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            if fmt == "d":
                row_str += f"{int(val):>{col_width}}"
            else:
                row_str += f"{val:>{col_width}{fmt}}"
        print(row_str)


def print_alignment(aligns, src_words, trg_words, method_name):
    """可视化打印对齐结果"""
    print(f"\n  {method_name}:")
    for s_idx, t_idx in aligns:
        print(f"    {src_words[s_idx]:>15s}  ({s_idx}) <--> ({t_idx})  {trg_words[t_idx]}")


# ============================================================
#  主流程
# ============================================================
def main():
    # ----------------------------------------------------------
    # 0. 定义测试句对
    # ----------------------------------------------------------
    print_header("0. 测试句对")

    # 中文-英文 对齐示例
    src_sentence = "Sir Nils Olav III. was knighted by the norwegian king ."
    trg_sentence = "Nils Olav der Dritte wurde vom norwegischen König zum Ritter geschlagen ."

    src_words = src_sentence.split()
    trg_words = trg_sentence.split()

    print(f"  源语言 (EN): {src_sentence}")
    print(f"  目标语言 (DE): {trg_sentence}")
    print(f"  源词数: {len(src_words)}, 目标词数: {len(trg_words)}")

    # ----------------------------------------------------------
    # 1. 加载预训练多语言模型
    # ----------------------------------------------------------
    print_header("1. 加载预训练模型 (bert-base-multilingual-cased)")
    print("  使用 mBERT 模型，第 8 层的隐藏状态作为词嵌入")
    print("  mBERT 在 104 种语言上预训练，不同语言共享相同的 embedding 空间")

    device = torch.device('cpu')
    embed_loader = EmbeddingLoader(
        model="bert-base-multilingual-cased",
        device=device,
        layer=8   # 使用第 8 层（从 0 开始计数）
    )

    # ----------------------------------------------------------
    # 2. BPE Tokenization
    # ----------------------------------------------------------
    print_header("2. BPE Tokenization（子词切分）")
    print("  mBERT 使用 WordPiece 子词分词器，可能将一个词拆成多个 token")

    l1_tokens = [embed_loader.tokenizer.tokenize(word) for word in src_words]
    l2_tokens = [embed_loader.tokenizer.tokenize(word) for word in trg_words]

    print(f"\n  源语言 token 化:")
    for word, tokens in zip(src_words, l1_tokens):
        print(f"    {word:>15s} -> {tokens}")

    print(f"\n  目标语言 token 化:")
    for word, tokens in zip(trg_words, l2_tokens):
        print(f"    {word:>15s} -> {tokens}")

    # 构建 BPE 展开列表
    bpe_src = [bpe for word_tokens in l1_tokens for bpe in word_tokens]
    bpe_trg = [bpe for word_tokens in l2_tokens for bpe in word_tokens]
    print(f"\n  BPE 展开 (src): {bpe_src}  (共 {len(bpe_src)} 个 token)")
    print(f"  BPE 展开 (trg): {bpe_trg}  (共 {len(bpe_trg)} 个 token)")

    # 构建 BPE -> 词 的映射
    l1_b2w_map = []
    for i, wlist in enumerate(l1_tokens):
        l1_b2w_map += [i for _ in wlist]
    l2_b2w_map = []
    for i, wlist in enumerate(l2_tokens):
        l2_b2w_map += [i for _ in wlist]

    print(f"\n  BPE->Word 映射 (src): {l1_b2w_map}")
    print(f"  BPE->Word 映射 (trg): {l2_b2w_map}")
    print("  例如: BPE token 'knight' 和 '##ed' 都映射到词索引 6 ('knighted')")

    # ----------------------------------------------------------
    # 3. 提取嵌入向量
    # ----------------------------------------------------------
    print_header("3. 提取 Transformer 第 8 层嵌入向量")

    with torch.no_grad():
        vectors = embed_loader.get_embed_list([src_words, trg_words])
        vectors = vectors.cpu().detach().numpy()

    # 截取到实际 token 长度（去掉 padding）
    vec_src = vectors[0, :len(bpe_src)]
    vec_trg = vectors[1, :len(bpe_trg)]

    print(f"  源语言嵌入形状: {vec_src.shape}  (BPE_tokens x hidden_dim)")
    print(f"  目标语言嵌入形状: {vec_trg.shape}  (BPE_tokens x hidden_dim)")
    print(f"  隐藏维度: {vec_src.shape[1]}")

    # ----------------------------------------------------------
    # 4. 计算 BPE 级别的余弦相似度矩阵
    # ----------------------------------------------------------
    print_header("4. 计算余弦相似度矩阵")
    print("  公式: sim(x, y) = (cosine_similarity(x, y) + 1) / 2")
    print("  归一化到 [0, 1] 区间")

    sim_bpe = (cosine_similarity(vec_src, vec_trg) + 1.0) / 2.0
    print(f"\n  BPE 级相似度矩阵形状: {sim_bpe.shape}")
    print_matrix(sim_bpe, bpe_src, bpe_trg, title="  BPE 级相似度矩阵:")

    # ----------------------------------------------------------
    # 5. Forward / Reverse / Intersection (ArgMax) 对齐
    # ----------------------------------------------------------
    print_header("5. ArgMax 对齐方法（Forward / Reverse / Intersection）")

    m, n = sim_bpe.shape

    # Forward: 每个源 token 选择相似度最大的目标 token
    forward = np.eye(n)[sim_bpe.argmax(axis=1)]   # m x n
    print("\n  Forward（前向）: 对于源句中的每个 token，选择目标句中相似度最高的 token")
    print("  实现: forward[i] = one_hot(argmax_j(sim[i, j]))")

    # Reverse: 每个目标 token 选择相似度最大的源 token
    backward = np.eye(m)[sim_bpe.argmax(axis=0)]   # n x m
    print("\n  Reverse（反向）: 对于目标句中的每个 token，选择源句中相似度最高的 token")
    print("  实现: backward[j] = one_hot(argmax_i(sim[i, j]))")

    # Intersection: 只保留双向都选中的对齐
    inter = forward * backward.transpose()
    print("\n  Intersection（交集/ArgMax）: 只保留 Forward 和 Reverse 都同意的对齐")
    print("  实现: inter = forward * backward^T  (逐元素乘)")
    print("  这是最保守的方法，精度最高")

    print_matrix(forward, bpe_src, bpe_trg, title="\n  Forward 对齐矩阵 (BPE 级):", fmt="d")
    print_matrix(backward.transpose(), bpe_src, bpe_trg, title="\n  Reverse 对齐矩阵 (BPE 级):", fmt="d")
    print_matrix(inter, bpe_src, bpe_trg, title="\n  Intersection 对齐矩阵 (BPE 级):", fmt="d")

    # ----------------------------------------------------------
    # 6. IterMax 对齐方法
    # ----------------------------------------------------------
    print_header("6. IterMax 对齐方法（迭代最大化）")
    print("""
  算法流程:
    1. 从 Intersection 开始作为初始对齐
    2. 对于尚未被对齐的 token，构建 mask
    3. 在 masked 的相似度矩阵上再次运行 ArgMax+Intersection
    4. 将新发现的对齐加入结果
    5. 重复直到没有新增对齐或达到最大迭代次数

  优点: 比纯 Intersection 有更高的召回率，同时维持较高精度
  alpha_ratio = 0.9 控制 mask 的衰减强度
    """)

    alpha_ratio = 0.9
    max_count = 2

    # 起始: Intersection
    iter_inter = forward * backward.transpose()

    if min(m, n) > 2:
        count = 1
        while count < max_count:
            # 构建 mask: 已对齐的 token 位置被遮蔽
            mask_x = 1.0 - np.tile(iter_inter.sum(1)[:, np.newaxis], (1, n)).clip(0.0, 1.0)
            mask_y = 1.0 - np.tile(iter_inter.sum(0)[np.newaxis, :], (m, 1)).clip(0.0, 1.0)
            mask = ((alpha_ratio * mask_x) + (alpha_ratio * mask_y)).clip(0.0, 1.0)
            mask_zeros = 1.0 - ((1.0 - mask_x) * (1.0 - mask_y))

            if mask_x.sum() < 1.0 or mask_y.sum() < 1.0:
                mask *= 0.0
                mask_zeros *= 0.0

            # 在 masked 相似度上再次 ArgMax
            new_sim = sim_bpe * mask
            fwd = np.eye(n)[new_sim.argmax(axis=1)] * mask_zeros
            bac = np.eye(m)[new_sim.argmax(axis=0)].transpose() * mask_zeros
            new_inter = fwd * bac

            if np.array_equal(iter_inter + new_inter, iter_inter):
                print(f"  第 {count} 次迭代: 没有新增对齐，提前停止")
                break
            iter_inter = iter_inter + new_inter
            print(f"  第 {count} 次迭代: 新增 {int(new_inter.sum())} 个对齐")
            count += 1

    print_matrix(iter_inter, bpe_src, bpe_trg, title="\n  IterMax 对齐矩阵 (BPE 级):", fmt="d")

    # ----------------------------------------------------------
    # 7. Max Weight Matching (最大权重匹配)
    # ----------------------------------------------------------
    print_header("7. Max Weight Matching（最大权重二部图匹配）")
    print("""
  算法原理:
    1. 将相似度矩阵建模为加权二部图（源 token 在一侧，目标 token 在另一侧）
    2. 边权重 = 相似度分数
    3. 使用 NetworkX 求解最大权重匹配（每个 token 最多被匹配一次）
    4. 保证匹配数量最大化（maxcardinality=True）

  特点: 一对一匹配，确保全局最优
    """)

    if HAS_NETWORKX:
        def permute(edge):
            if edge[0] < sim_bpe.shape[0]:
                return edge[0], edge[1] - sim_bpe.shape[0]
            else:
                return edge[1], edge[0] - sim_bpe.shape[0]

        G = from_biadjacency_matrix(csr_matrix(sim_bpe))
        matching = nx.max_weight_matching(G, maxcardinality=True)
        matching = [permute(x) for x in matching]
        matching = sorted(matching, key=lambda x: x[0])
        mwmf_matrix = np.zeros_like(sim_bpe)
        for edge in matching:
            mwmf_matrix[edge[0], edge[1]] = 1

        print_matrix(mwmf_matrix, bpe_src, bpe_trg, title="  MWMF 对齐矩阵 (BPE 级):", fmt="d")
    else:
        print("  [跳过] 未安装 networkx，无法运行 Max Weight Matching")
        mwmf_matrix = None

    # ----------------------------------------------------------
    # 8. BPE -> 词级别映射
    # ----------------------------------------------------------
    print_header("8. BPE 对齐 -> 词级别对齐的映射")
    print("""
  BPE 级别的对齐需要映射回词级别:
    - 如果 BPE token i 属于源词 w_s, BPE token j 属于目标词 w_t
    - 则 (i, j) 的 BPE 对齐 映射为 (w_s, w_t) 的词对齐
    - 多个 BPE 对齐可能合并到同一个词对
    - 使用 set 去重后排序
    """)

    def bpe_to_word_aligns(align_matrix, l1_map, l2_map):
        """将 BPE 级对齐矩阵转换为词级对齐"""
        aligns = set()
        for i in range(align_matrix.shape[0]):
            for j in range(align_matrix.shape[1]):
                if align_matrix[i, j] > 0:
                    aligns.add((l1_map[i], l2_map[j]))
        return sorted(aligns)

    # 提取各方法的词级对齐
    fwd_aligns = bpe_to_word_aligns(forward, l1_b2w_map, l2_b2w_map)
    rev_aligns = bpe_to_word_aligns(backward.transpose(), l1_b2w_map, l2_b2w_map)
    inter_aligns = bpe_to_word_aligns(inter, l1_b2w_map, l2_b2w_map)
    itermax_aligns = bpe_to_word_aligns(iter_inter, l1_b2w_map, l2_b2w_map)
    if mwmf_matrix is not None:
        mwmf_aligns = bpe_to_word_aligns(mwmf_matrix, l1_b2w_map, l2_b2w_map)

    # ----------------------------------------------------------
    # 9. 输出最终对齐结果
    # ----------------------------------------------------------
    print_header("9. 最终词级别对齐结果")

    print(f"\n  源语言 :  {' | '.join(f'{i}:{w}' for i, w in enumerate(src_words))}")
    print(f"  目标语言:  {' | '.join(f'{i}:{w}' for i, w in enumerate(trg_words))}")

    print_alignment(fwd_aligns, src_words, trg_words, "Forward（前向 - 高召回）")
    print_alignment(rev_aligns, src_words, trg_words, "Reverse（反向 - 高召回）")
    print_alignment(inter_aligns, src_words, trg_words, "Intersection / ArgMax（交集 - 高精度）")
    print_alignment(itermax_aligns, src_words, trg_words, "IterMax（迭代 - 平衡精度/召回）")
    if mwmf_matrix is not None:
        print_alignment(mwmf_aligns, src_words, trg_words, "Max Weight Matching（最大权重匹配 - 一对一）")

    # ----------------------------------------------------------
    # 10. 使用 SentenceAligner 高层 API 验证
    # ----------------------------------------------------------
    print_header("10. 使用 SentenceAligner 高层 API 验证结果一致性")

    aligner = SentenceAligner(model="bert", token_type="bpe", matching_methods="mai", device="cpu")
    result = aligner.get_word_aligns(src_sentence, trg_sentence)

    for method_name, aligns in result.items():
        print(f"\n  {method_name}: {aligns}")

    # 验证手动实现与 API 结果一致
    print("\n  --- 一致性验证 ---")
    api_inter = result.get("inter", [])
    api_mwmf = result.get("mwmf", [])
    api_itermax = result.get("itermax", [])

    assert inter_aligns == api_inter, f"Intersection 不一致: {inter_aligns} vs {api_inter}"
    print("  Intersection: 手动实现 == API 结果 ✓")

    if mwmf_matrix is not None:
        assert mwmf_aligns == api_mwmf, f"MWMF 不一致: {mwmf_aligns} vs {api_mwmf}"
        print("  MWMF:         手动实现 == API 结果 ✓")

    assert itermax_aligns == api_itermax, f"IterMax 不一致: {itermax_aligns} vs {api_itermax}"
    print("  IterMax:      手动实现 == API 结果 ✓")

    # ----------------------------------------------------------
    # 11. 额外示例: 中-英 对齐
    # ----------------------------------------------------------
    print_header("11. 额外示例: 中文-英文对齐")

    src_zh = "我 喜欢 自然 语言 处理"
    trg_en = "I like natural language processing"

    print(f"  中文: {src_zh}")
    print(f"  英文: {trg_en}")

    result_zh = aligner.get_word_aligns(src_zh, trg_en)

    zh_words = src_zh.split()
    en_words = trg_en.split()

    for method_name, aligns in result_zh.items():
        print_alignment(aligns, zh_words, en_words, method_name)

    # ----------------------------------------------------------
    # 12. Distortion（位置扭曲）示例
    # ----------------------------------------------------------
    print_header("12. 位置扭曲 (Distortion) 效果对比")
    print("""
  位置扭曲给相似度矩阵加入位置偏差:
    distortion_mask[i,j] = 1.0 - ((pos_x[i,j] - pos_y[i,j])^2) * ratio
  效果: 距离越远的词对，相似度被更多地压低
  ratio=0.0 表示不扭曲（默认），ratio 越大位置约束越强
    """)

    aligner_no_dist = SentenceAligner(model="bert", token_type="bpe", matching_methods="a", device="cpu", layer=8)
    aligner_dist = SentenceAligner(model="bert", token_type="bpe", matching_methods="a", device="cpu", layer=8)
    aligner_dist.distortion = 0.5

    src_swap = "the cat sat on the mat"
    trg_swap = "auf der Matte saß die Katze"

    print(f"\n  源语言: {src_swap}")
    print(f"  目标语言: {trg_swap}")
    print("  (注意: 词序有明显差异)")

    r1 = aligner_no_dist.get_word_aligns(src_swap, trg_swap)
    r2 = aligner_dist.get_word_aligns(src_swap, trg_swap)

    print(f"\n  无位置扭曲 (distortion=0.0):")
    print(f"    inter: {r1['inter']}")
    print(f"\n  有位置扭曲 (distortion=0.5):")
    print(f"    inter: {r2['inter']}")

    # ----------------------------------------------------------
    # 13. Word 模式 vs BPE 模式
    # ----------------------------------------------------------
    print_header("13. Word 模式 vs BPE 模式")
    print("""
  BPE 模式 (默认):
    - 在子词 (BPE token) 级别计算相似度
    - 然后将子词对齐映射回词级别
    - 一个词可能产生多个对齐（因为含多个子词）

  Word 模式:
    - 先将同一个词内的所有子词嵌入取平均
    - 在词级别计算相似度
    - 直接输出词级对齐
    """)

    aligner_bpe = SentenceAligner(model="bert", token_type="bpe", matching_methods="a", device="cpu")
    aligner_word = SentenceAligner(model="bert", token_type="word", matching_methods="a", device="cpu")

    r_bpe = aligner_bpe.get_word_aligns(src_sentence, trg_sentence)
    r_word = aligner_word.get_word_aligns(src_sentence, trg_sentence)

    print(f"\n  BPE  模式 inter: {r_bpe['inter']}")
    print(f"  Word 模式 inter: {r_word['inter']}")

    # ----------------------------------------------------------
    # 完成
    # ----------------------------------------------------------
    print_header("分析完成")
    print("""
  SimAlign 核心流程总结:
    ┌─────────────┐
    │  输入句子对  │
    └──────┬──────┘
           ▼
    ┌─────────────────┐
    │  BPE Tokenize    │  WordPiece 子词切分
    └──────┬──────────┘
           ▼
    ┌─────────────────┐
    │  mBERT Layer 8   │  提取上下文嵌入
    └──────┬──────────┘
           ▼
    ┌─────────────────┐
    │  Cosine Sim      │  计算余弦相似度矩阵
    │  + Distortion    │  (可选) 位置偏差
    └──────┬──────────┘
           ▼
    ┌─────────────────────────────────────┐
    │  对齐抽取方法 (任选一种或多种):      │
    │  - Forward   (前向 argmax)           │
    │  - Reverse   (反向 argmax)           │
    │  - Inter     (双向交集, 高精度)      │
    │  - IterMax   (迭代扩展, 平衡)        │
    │  - MWMF      (最大权重匹配, 一对一)  │
    └──────┬──────────────────────────────┘
           ▼
    ┌─────────────────┐
    │  BPE -> 词映射   │  子词对齐合并为词对齐
    └──────┬──────────┘
           ▼
    ┌─────────────────┐
    │  输出: [(i,j)]  │  词对齐索引对列表
    └─────────────────┘
    """)


if __name__ == "__main__":
    main()
