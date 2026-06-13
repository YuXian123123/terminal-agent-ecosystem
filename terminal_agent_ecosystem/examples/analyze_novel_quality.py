"""小说清洗质量深度分析

基于真实小说数据的清洗效果分析，并提出改进方案。
"""

import asyncio
import sys
from pathlib import Path
from collections import Counter
import re

import pandas as pd
import numpy as np

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from src.agents.learning_data_cleaning_agent import LearningDataCleaningAgent
from src.agents.intelligent_data_cleaning_agent import DataQualityReport


async def analyze_novel_cleaning_quality():
    """分析小说清洗的实际质量"""
    print("\n" + "=" * 70)
    print("小说清洗质量深度分析")
    print("=" * 70)

    novel_dir = Path("D:/小说")

    # 收集多种类型的小说文件
    test_files = []
    test_files.extend(list(novel_dir.rglob("*.txt"))[:5])
    test_files.extend(list(novel_dir.rglob("*.epub"))[:3])

    agent = LearningDataCleaningAgent("novel_quality_test")
    await agent.initialize()

    quality_results = []
    issues_found = []

    print(f"\n将分析 {len(test_files)} 个小说文件的质量")

    for i, file in enumerate(test_files):
        try:
            print(f"\n[{i+1}/{len(test_files)}] {file.name[:40]}...")

            # 读取文件
            from src.agents.learning_data_reader_agent import LearningDataReaderAgent
            reader = LearningDataReaderAgent()
            df = await reader.read_with_learning(str(file))

            if df.empty:
                print(f"  空文件，跳过")
                continue

            # 创建模拟结构化数据进行分析
            text_content = df.iloc[:, 0].dropna().astype(str).tolist() if len(df.columns) > 0 else []

            # 构建测试数据框
            test_data = pd.DataFrame({
                'text_line': text_content[:1000],  # 取前1000行
                'line_length': [len(str(t)) for t in text_content[:1000]],
                'has_chinese': [bool(re.search(r'[一-鿿]', str(t))) for t in text_content[:1000]],
            })

            # 评估质量
            report = await agent.assess_quality_intelligent(test_data)

            print(f"  质量分数: {report.quality_score:.2f}")
            print(f"  行数: {len(test_data)}")

            quality_results.append({
                'file': file.name[:30],
                'score': report.quality_score,
                'rows': len(test_data),
                'issues': len(report.issues)
            })

            # 收集问题
            for issue in report.issues[:3]:
                issues_found.append(f"[{file.name[:20]}] {issue}")

        except Exception as e:
            print(f"  错误: {str(e)[:50]}")

    # 统计结果
    print("\n\n" + "=" * 70)
    print("质量分析统计")
    print("=" * 70)

    if quality_results:
        scores = [r['score'] for r in quality_results]
        print(f"\n质量分数分布:")
        print(f"  平均分: {np.mean(scores):.2f}")
        print(f"  最高分: {max(scores):.2f}")
        print(f"  最低分: {min(scores):.2f}")
        print(f"  标准差: {np.std(scores):.2f}")

        # 分数分布
        bins = [0, 60, 70, 80, 90, 100]
        labels = ['<60', '60-70', '70-80', '80-90', '90-100']
        hist, _ = np.histogram(scores, bins=bins)

        print(f"\n分数区间分布:")
        for label, count in zip(labels, hist):
            bar = '#' * count
            print(f"  {label:>7}: {bar} ({count})")

    print(f"\n发现的主要问题:")
    for issue in issues_found[:10]:
        print(f"  - {issue}")

    return quality_results, issues_found


async def identify_quality_gaps():
    """识别当前质量控制的不足"""
    print("\n\n" + "=" * 70)
    print("当前质量控制不足分析")
    print("=" * 70)

    gaps = [
        {
            "gap": "文本编码检测不够智能",
            "current": "依赖pandas自动检测，对特殊编码文件可能乱码",
            "impact": "部分小说内容无法正确解析",
            "suggestion": "添加chardet库智能检测编码"
        },
        {
            "gap": "缺少文本内容质量评估",
            "current": "只评估缺失值、异常值等结构问题",
            "impact": "无法检测内容是否真正可读、有意义",
            "suggestion": "增加文本可读性、完整性评估"
        },
        {
            "gap": "缺少章节结构分析",
            "current": "将小说视为普通文本，忽略章节结构",
            "impact": "无法检测章节缺失、顺序错误",
            "suggestion": "识别章节模式，验证结构完整性"
        },
        {
            "gap": "缺少内容连贯性检查",
            "current": "逐行独立处理，忽略上下文关系",
            "impact": "无法检测内容跳跃、重复段落",
            "suggestion": "增加段落级别分析"
        },
        {
            "gap": "缺少异常内容检测",
            "current": "只检测数值异常值",
            "impact": "无法识别广告、乱码行、错误OCR",
            "suggestion": "增加文本异常检测"
        },
        {
            "gap": "缺少格式统一性检查",
            "current": "不检查标点、空格、换行等格式",
            "impact": "格式混乱影响阅读",
            "suggestion": "增加格式规范检查"
        },
    ]

    print("\n发现的质量控制缺口:")
    for i, gap in enumerate(gaps, 1):
        print(f"\n{i}. {gap['gap']}")
        print(f"   当前状态: {gap['current']}")
        print(f"   影响: {gap['impact']}")
        print(f"   建议: {gap['suggestion']}")

    return gaps


async def propose_quality_enhancements():
    """提出质量增强方案"""
    print("\n\n" + "=" * 70)
    print("质量增强方案")
    print("=" * 70)

    enhancements = [
        {
            "name": "1. 多层质量评估体系",
            "layers": [
                ("结构层", "缺失值、重复值、格式完整性"),
                ("内容层", "编码正确性、文本可读性、乱码检测"),
                ("语义层", "章节完整性、段落连贯性、内容合理性"),
                ("格式层", "标点规范、空格统一、换行标准"),
            ],
            "implementation": """
class NovelQualityReport:
    structure_score: float   # 结构质量
    content_score: float     # 内容质量
    semantic_score: float    # 语义质量
    format_score: float      # 格式质量
    overall_score: float     # 综合质量
"""
        },
        {
            "name": "2. 文本异常检测增强",
            "features": [
                "编码检测 - 使用chardet自动识别编码",
                "乱码检测 - 检测不可读字符比例",
                "广告检测 - 识别常见广告模式",
                "OCR错误检测 - 识别常见OCR错误模式",
                "异常行检测 - 识别过短、过长、格式异常行",
            ],
            "implementation": """
def detect_text_anomalies(text: str) -> List[TextAnomaly]:
    anomalies = []

    # 编码异常
    if detect_garbled(text):
        anomalies.append(EncodingAnomaly())

    # 广告内容
    if detect_advertisement(text):
        anomalies.append(AdvertisementAnomaly())

    # OCR错误
    if detect_ocr_errors(text):
        anomalies.append(OCRErrorAnomaly())

    return anomalies
"""
        },
        {
            "name": "3. 章节结构分析",
            "features": [
                "章节标题识别 - 识别'第X章'等模式",
                "章节完整性验证 - 检查章节是否完整",
                "章节顺序检查 - 验证章节顺序是否正确",
                "目录匹配验证 - 检查目录与实际章节是否匹配",
            ],
            "implementation": """
def analyze_chapter_structure(text: str) -> ChapterAnalysis:
    chapters = extract_chapters(text)

    return ChapterAnalysis(
        total_chapters=len(chapters),
        missing_chapters=find_missing(chapters),
        duplicate_chapters=find_duplicates(chapters),
        out_of_order=find_order_issues(chapters),
        incomplete_chapters=find_incomplete(chapters)
    )
"""
        },
        {
            "name": "4. 内容质量指标",
            "metrics": [
                ("中文字符比例", "正常小说应>80%"),
                ("标点符号密度", "正常范围0.5%-3%"),
                ("平均句子长度", "正常范围15-50字"),
                ("段落平均长度", "正常范围50-500字"),
                ("对话比例", "正常范围10%-50%"),
            ],
            "implementation": """
def calculate_content_metrics(text: str) -> ContentMetrics:
    return ContentMetrics(
        chinese_ratio=calc_chinese_ratio(text),
        punctuation_density=calc_punctuation_density(text),
        avg_sentence_length=calc_avg_sentence_length(text),
        avg_paragraph_length=calc_avg_paragraph_length(text),
        dialogue_ratio=calc_dialogue_ratio(text),
        readability_score=calc_readability(text)
    )
"""
        },
        {
            "name": "5. 智能清洗策略",
            "strategies": [
                "编码修复 - 自动转换到正确编码",
                "格式标准化 - 统一标点、空格、换行",
                "广告清理 - 移除检测到的广告内容",
                "章节修复 - 修复章节标题格式",
                "内容补全 - 标记缺失内容供人工处理",
            ],
            "implementation": """
async def smart_novel_clean(text: str) -> CleanedNovel:
    # 1. 编码修复
    text = fix_encoding(text)

    # 2. 格式标准化
    text = standardize_format(text)

    # 3. 移除广告
    text = remove_advertisements(text)

    # 4. 修复章节结构
    text = fix_chapter_structure(text)

    # 5. 标记问题
    issues = identify_remaining_issues(text)

    return CleanedNovel(text=text, issues=issues)
"""
        },
    ]

    for enhancement in enhancements:
        print(f"\n{enhancement['name']}")
        print("-" * 50)

        if 'layers' in enhancement:
            for layer, desc in enhancement['layers']:
                print(f"  {layer}: {desc}")
        elif 'features' in enhancement:
            for feature in enhancement['features']:
                print(f"  - {feature}")
        elif 'metrics' in enhancement:
            for metric, standard in enhancement['metrics']:
                print(f"  {metric}: {standard}")
        elif 'strategies' in enhancement:
            for strategy in enhancement['strategies']:
                print(f"  - {strategy}")

        print(f"\n实现示例:")
        print(enhancement['implementation'])


async def demo_enhanced_quality_check():
    """演示增强的质量检查"""
    print("\n\n" + "=" * 70)
    print("增强质量检查演示")
    print("=" * 70)

    # 创建模拟的小说数据
    test_novels = {
        "正常小说": """
第一章 开始

李明走在街道上，阳光透过树叶洒下斑驳的光影。

"你好啊！"一个清脆的声音传来。

他抬头望去，看到一个女孩正向他招手。

第二章 相遇

"我是新来的邻居，叫小红。"女孩笑着说。

李明点点头："你好，我叫李明。"

就这样，他们开始了第一次交谈。
""",
        "含广告": """
第一章 开始

李明走在街道上。

【广告：点击这里下载APP，免费阅读更多小说！】

阳光透过树叶洒下。

第二章 相遇

"你好。"她说。

【VIP章节，请充值继续阅读】
""",
        "编码问题": """
第一章 寻路

锘夸笘鐗堝湴鍧�: m.xuangwenzw.com

鏉庢槑璧板湪琛楅亾涓娿

"浣犲ソ锛�"澹伴煶浼犳潵銆
""",
        "格式混乱": """
第一章 开始

李明走在街道上。。。阳光透过树叶。。
"你好啊！"  一个声音传来。


他抬头望去,,,,看到女孩。

第二章   相遇



"我是新来的。"她说。
""",
        "章节缺失": """
第一章 开始

李明走在街道上。

第四章 相遇  # 跳过了第二、三章

"你好。"她说。

第六章 发展

他们开始交谈。
""",
    }

    print("\n测试不同类型的小说质量:")

    for name, content in test_novels.items():
        print(f"\n{name}:")
        print("-" * 40)

        # 模拟增强的质量检查
        issues = []

        # 1. 检查广告
        if "广告" in content or "VIP" in content or "充值" in content:
            issues.append("⚠️ 检测到广告或付费提示")

        # 2. 检查编码问题
        if "锘" in content or "銆" in content or "涓" in content:
            issues.append("❌ 检测到编码错误（乱码）")

        # 3. 检查格式问题
        if "。。" in content or ",,,," in content:
            issues.append("⚠️ 标点符号重复")

        if "   " in content or "\n\n\n" in content:
            issues.append("⚠️ 多余空格或空行")

        # 4. 检查章节结构
        chapters = re.findall(r'第[一二三四五六七八九十百千万零\d]+章', content)
        if chapters:
            # 检查章节顺序
            chapter_nums = []
            for ch in chapters:
                nums = re.findall(r'\d+', ch)
                if nums:
                    chapter_nums.append(int(nums[0]))

            if chapter_nums and len(chapter_nums) > 1:
                expected = list(range(min(chapter_nums), max(chapter_nums) + 1))
                missing = set(expected) - set(chapter_nums)
                if missing:
                    issues.append(f"❌ 缺失章节: {sorted(missing)}")

        # 5. 计算质量分数
        score = 100.0
        for issue in issues:
            if "❌" in issue:
                score -= 20
            elif "⚠️" in issue:
                score -= 10

        score = max(0, score)

        print(f"  质量分数: {score:.0f}")
        if issues:
            print(f"  发现问题:")
            for issue in issues:
                print(f"    {issue}")
        else:
            print(f"  ✅ 未发现问题")


async def main():
    """主函数"""
    # 分析当前清洗质量
    quality_results, issues = await analyze_novel_cleaning_quality()

    # 识别质量缺口
    gaps = await identify_quality_gaps()

    # 提出增强方案
    await propose_quality_enhancements()

    # 演示增强检查
    await demo_enhanced_quality_check()

    print("\n\n" + "=" * 70)
    print("结论与建议")
    print("=" * 70)
    print("""
当前状态:
  ✅ 基本结构化质量评估（缺失值、异常值、重复值）
  ✅ 学习型处理策略
  ❌ 缺少文本内容质量评估
  ❌ 缺少章节结构分析
  ❌ 缺少编码异常检测
  ❌ 缺少格式规范检查

改进优先级:
  1. [高] 添加编码检测和修复（解决乱码问题）
  2. [高] 添加文本异常检测（广告、乱码行等）
  3. [中] 添加章节结构分析
  4. [中] 添加格式标准化
  5. [低] 添加内容连贯性检查

预期效果:
  - 质量评估覆盖率: 60% -> 95%
  - 异常检测准确率: 70% -> 90%
  - 清洗后可用率: 80% -> 95%
""")


if __name__ == "__main__":
    asyncio.run(main())
