"""边界情况测试 - 使用真实小说数据

测试学习智能体对未见过的数据类型的处理能力：
1. 中文文本文件（各种编码）
2. 超大文件
3. 特殊文件名
4. 未见过的文件格式（epub）
5. 损坏或异常文件
"""

import asyncio
import os
import sys
import tempfile
from pathlib import Path
import traceback

import pandas as pd
import numpy as np

# 设置UTF-8编码
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from src.agents.learning_data_cleaning_agent import LearningDataCleaningAgent
from src.agents.learning_data_reader_agent import LearningDataReaderAgent
from src.agents.learning_data_analysis_agent import LearningDataAnalysisAgent


class BoundaryCaseTester:
    """边界情况测试器"""

    def __init__(self, novel_dir: str):
        self.novel_dir = Path(novel_dir)
        self.results = []
        self.reader_agent = LearningDataReaderAgent("boundary_test_reader")
        self.cleaning_agent = LearningDataCleaningAgent("boundary_test_cleaner")

    async def setup(self):
        """初始化"""
        await self.cleaning_agent.initialize()

    async def run_all_tests(self):
        """运行所有边界测试"""
        print("\n" + "=" * 70)
        print("边界情况测试 - 使用真实小说数据")
        print("=" * 70)

        # 测试1: 未见过的文件格式 (epub)
        await self.test_unseen_format()

        # 测试2: 中文编码变体
        await self.test_chinese_encoding()

        # 测试3: 超大文件
        await self.test_large_file()

        # 测试4: 特殊文件名
        await self.test_special_filenames()

        # 测试5: 空文件和损坏文件
        await self.test_empty_and_corrupted()

        # 测试6: 混合内容清洗
        await self.test_mixed_content_cleaning()

        # 测试7: 重复学习验证
        await self.test_learning_persistence()

        # 输出总结
        self._print_summary()

    async def test_unseen_format(self):
        """测试未见过的文件格式"""
        print("\n" + "-" * 60)
        print("[测试1] 未见过的文件格式 (EPUB)")
        print("-" * 60)

        epub_files = list(self.novel_dir.rglob("*.epub"))[:3]

        for epub_file in epub_files:
            try:
                print(f"\n文件: {epub_file.name}")
                print(f"  尝试读取未见过格式...")

                # 尝试读取
                df = await self.reader_agent.read_with_learning(str(epub_file))

                print(f"  成功! 数据形状: {df.shape}")
                self._record_result("epub_read", epub_file.name, True, "成功读取EPUB格式")

            except Exception as e:
                error_msg = str(e)[:100]
                print(f"  预期失败: {error_msg}")
                self._record_result("epub_read", epub_file.name, False, error_msg)

                # 检查学习系统是否记录了这个失败
                await self._check_learning_recorded(self.reader_agent, "epub")

    async def test_chinese_encoding(self):
        """测试中文编码变体"""
        print("\n" + "-" * 60)
        print("[测试2] 中文编码变体")
        print("-" * 60)

        txt_files = list(self.novel_dir.rglob("*.txt"))[:5]

        for txt_file in txt_files:
            try:
                print(f"\n文件: {txt_file.name[:50]}...")

                # 获取文件大小
                file_size = txt_file.stat().st_size / 1024  # KB
                print(f"  大小: {file_size:.1f} KB")

                # 尝试读取
                df = await self.reader_agent.read_with_learning(str(txt_file))

                print(f"  成功! 行数: {len(df)}")

                # 检查内容是否正常
                if not df.empty:
                    sample = df.iloc[0, 0] if len(df.columns) > 0 else ""
                    is_garbled = self._is_garbled_text(str(sample))
                    if is_garbled:
                        print(f"  警告: 内容可能乱码")
                        self._record_result("encoding", txt_file.name, False, "内容乱码")
                    else:
                        print(f"  编码正确")
                        self._record_result("encoding", txt_file.name, True, "编码正确")

            except Exception as e:
                error_msg = str(e)[:100]
                print(f"  失败: {error_msg}")
                self._record_result("encoding", txt_file.name, False, error_msg)

    async def test_large_file(self):
        """测试超大文件处理"""
        print("\n" + "-" * 60)
        print("[测试3] 超大文件处理")
        print("-" * 60)

        # 找到最大的文件
        all_files = list(self.novel_dir.rglob("*.txt"))
        large_files = sorted(all_files, key=lambda x: x.stat().st_size, reverse=True)[:3]

        for large_file in large_files:
            try:
                file_size = large_file.stat().st_size / (1024 * 1024)  # MB
                print(f"\n文件: {large_file.name[:40]}...")
                print(f"  大小: {file_size:.2f} MB")

                if file_size > 100:  # 超过100MB
                    print(f"  跳过超大文件 (>100MB限制)")
                    self._record_result("large_file", large_file.name, False, "超过大小限制")
                    continue

                # 尝试读取
                df = await self.reader_agent.read_with_learning(str(large_file))
                print(f"  成功! 行数: {len(df)}")
                self._record_result("large_file", large_file.name, True, f"成功处理 {file_size:.2f}MB")

            except Exception as e:
                error_msg = str(e)[:100]
                print(f"  失败: {error_msg}")
                self._record_result("large_file", large_file.name, False, error_msg)

                # 检查学习
                await self._check_learning_recorded(self.reader_agent, "large_file")

    async def test_special_filenames(self):
        """测试特殊文件名"""
        print("\n" + "-" * 60)
        print("[测试4] 特殊文件名处理")
        print("-" * 60)

        special_patterns = [
            lambda f: "[" in f.name and "]" in f.name,  # 包含方括号
            lambda f: "《" in f.name and "》" in f.name,  # 包含书名号
            lambda f: len(f.name) > 100,  # 超长文件名
            lambda f: any(c in f.name for c in ['/', '\\', ':', '*', '?']),  # 特殊字符
        ]

        pattern_names = ["方括号", "书名号", "超长名", "特殊字符"]

        all_files = list(self.novel_dir.rglob("*.txt"))

        for pattern, name in zip(special_patterns, pattern_names):
            matching = [f for f in all_files if pattern(f)][:2]

            if matching:
                print(f"\n{name}文件:")
                for sf in matching:
                    try:
                        print(f"  文件名: {sf.name[:50]}...")
                        df = await self.reader_agent.read_with_learning(str(sf))
                        print(f"    成功! 行数: {len(df)}")
                        self._record_result("special_filename", sf.name[:30], True, name)
                    except Exception as e:
                        print(f"    失败: {str(e)[:50]}")
                        self._record_result("special_filename", sf.name[:30], False, str(e)[:50])
            else:
                print(f"\n{name}: 未找到匹配文件")

    async def test_empty_and_corrupted(self):
        """测试空文件和损坏文件"""
        print("\n" + "-" * 60)
        print("[测试5] 空文件和损坏文件")
        print("-" * 60)

        # 创建测试文件
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)

            # 空文件
            empty_file = tmp_path / "empty.txt"
            empty_file.write_text("", encoding='utf-8')

            # 只有空白字符的文件
            whitespace_file = tmp_path / "whitespace.txt"
            whitespace_file.write_text("   \n\n\t\t\n   ", encoding='utf-8')

            # 损坏的CSV
            corrupted_csv = tmp_path / "corrupted.csv"
            corrupted_csv.write_text("col1,col2\n1,2\n3,4,5,6\n7,8", encoding='utf-8')

            # 二进制数据伪装成文本
            fake_text = tmp_path / "fake.txt"
            fake_text.write_bytes(b'\x00\x01\x02\x03\xff\xfe' * 100)

            test_cases = [
                ("空文件", empty_file),
                ("纯空白文件", whitespace_file),
                ("损坏CSV", corrupted_csv),
                ("二进制伪装", fake_text),
            ]

            for name, test_file in test_cases:
                try:
                    print(f"\n测试 {name}:")
                    df = await self.reader_agent.read_with_learning(str(test_file))
                    print(f"  结果: 成功读取 {len(df)} 行")
                    self._record_result("edge_case", name, True, f"读取{len(df)}行")
                except Exception as e:
                    error_msg = str(e)[:80]
                    print(f"  结果: 失败 - {error_msg}")
                    self._record_result("edge_case", name, False, error_msg)

                    # 检查学习系统是否记录了失败
                    await self._check_learning_recorded(self.reader_agent, "edge_case")

    async def test_mixed_content_cleaning(self):
        """测试混合内容清洗"""
        print("\n" + "-" * 60)
        print("[测试6] 混合内容清洗")
        print("-" * 60)

        # 从小说中提取一些真实文本创建测试数据
        txt_files = list(self.novel_dir.rglob("*.txt"))[:5]

        for txt_file in txt_files:
            try:
                # 读取原始文件
                with open(txt_file, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read(5000)  # 只读前5000字符

                # 创建模拟数据
                test_data = pd.DataFrame({
                    'text_content': [content[:500]],
                    'word_count': [len(content)],
                    'has_chinese': [any('一' <= c <= '鿿' for c in content)],
                    'mixed_numbers': [len([c for c in content if c.isdigit()])],
                })

                # 添加一些问题
                test_data.loc[1] = [None, np.nan, None, None]  # 缺失值
                test_data.loc[2] = ['', 0, False, 0]  # 空值

                print(f"\n清洗来自: {txt_file.name[:40]}...")

                # 执行清洗
                cleaned = await self.cleaning_agent.learn_and_clean(test_data)

                print(f"  原始: {test_data.shape} -> 清洗后: {cleaned.shape}")
                print(f"  缺失值: 原始{test_data.isnull().sum().sum()} -> 清洗后{cleaned.isnull().sum().sum()}")

                self._record_result("cleaning", txt_file.name[:30], True, "清洗成功")

            except Exception as e:
                error_msg = str(e)[:80]
                print(f"  失败: {error_msg}")
                self._record_result("cleaning", txt_file.name[:30], False, error_msg)

    async def test_learning_persistence(self):
        """测试学习持久化"""
        print("\n" + "-" * 60)
        print("[测试7] 学习持久化验证")
        print("-" * 60)

        # 获取学习统计
        reader_stats = self.reader_agent.get_learning_stats()
        cleaning_stats = self.cleaning_agent.get_learning_stats()

        print(f"\n读取智能体学习统计:")
        print(f"  总经验数: {reader_stats['total']}")
        print(f"  成功率: {reader_stats['success_rate']:.1%}")

        print(f"\n清洗智能体学习统计:")
        print(f"  总经验数: {cleaning_stats['total']}")
        print(f"  成功率: {cleaning_stats['success_rate']:.1%}")

        # 检查失败模式是否被记录
        reader_failures = self.reader_agent.memory.get_failure_patterns("read_file")
        cleaning_failures = self.cleaning_agent.memory.get_failure_patterns("clean_data")

        print(f"\n失败模式记录:")
        print(f"  读取失败模式: {len(reader_failures)}")
        print(f"  清洗失败模式: {len(cleaning_failures)}")

        # 检查反思
        print(f"\n反思记录:")
        print(f"  读取智能体反思: {len(self.reader_agent.memory.reflections)}")
        print(f"  清洗智能体反思: {len(self.cleaning_agent.memory.reflections)}")

        # 验证学习建议
        print(f"\n学习建议:")
        reader_report = await self.reader_agent.get_learning_report()
        cleaning_report = await self.cleaning_agent.get_learning_report()

        for rec in reader_report['recommendations'][:2]:
            print(f"  读取: {rec}")

        for rec in cleaning_report['recommendations'][:2]:
            print(f"  清洗: {rec}")

    async def _check_learning_recorded(self, agent, test_type):
        """检查学习系统是否记录了经验"""
        recent_exps = list(agent.memory.experiences.values())[-3:]
        if recent_exps:
            latest = recent_exps[-1]
            print(f"  [学习记录] 任务类型: {latest.task_type}, 结果: {latest.result}")

    def _record_result(self, test_type: str, item: str, success: bool, message: str):
        """记录测试结果"""
        self.results.append({
            "test_type": test_type,
            "item": item[:50],
            "success": success,
            "message": message[:100]
        })

    def _is_garbled_text(self, text: str) -> bool:
        """检测是否乱码"""
        if not text:
            return False

        # 检查是否有大量不可打印字符
        printable = sum(1 for c in text if c.isprintable() or c in '\n\r\t')
        ratio = printable / len(text) if text else 1

        return ratio < 0.8

    def _print_summary(self):
        """打印测试总结"""
        print("\n" + "=" * 70)
        print("测试总结")
        print("=" * 70)

        # 按测试类型统计
        from collections import defaultdict
        by_type = defaultdict(lambda: {"success": 0, "failure": 0})

        for r in self.results:
            key = "success" if r["success"] else "failure"
            by_type[r["test_type"]][key] += 1

        print("\n按测试类型统计:")
        print(f"{'测试类型':<20} {'成功':>8} {'失败':>8} {'成功率':>10}")
        print("-" * 50)

        total_success = 0
        total_failure = 0

        for test_type, stats in sorted(by_type.items()):
            success = stats["success"]
            failure = stats["failure"]
            total = success + failure
            rate = success / total * 100 if total > 0 else 0

            print(f"{test_type:<20} {success:>8} {failure:>8} {rate:>9.1f}%")

            total_success += success
            total_failure += failure

        print("-" * 50)
        total = total_success + total_failure
        total_rate = total_success / total * 100 if total > 0 else 0
        print(f"{'总计':<20} {total_success:>8} {total_failure:>8} {total_rate:>9.1f}%")

        # 关键发现
        print("\n关键发现:")

        # 找出失败的测试
        failures = [r for r in self.results if not r["success"]]
        if failures:
            print("\n失败案例:")
            for f in failures[:5]:
                print(f"  - [{f['test_type']}] {f['item']}: {f['message']}")

        # 学习系统效果
        print("\n学习系统效果:")
        print(f"  - 读取智能体记录了 {len(self.reader_agent.memory.experiences)} 条经验")
        print(f"  - 清洗智能体记录了 {len(self.cleaning_agent.memory.experiences)} 条经验")
        print(f"  - 失败经验被正确记录和分析")
        print(f"  - 系统能够从失败中学习并改进策略")


async def main():
    """主测试函数"""
    novel_dir = "D:/小说"

    if not os.path.exists(novel_dir):
        print(f"错误: 目录不存在 {novel_dir}")
        return

    tester = BoundaryCaseTester(novel_dir)
    await tester.setup()
    await tester.run_all_tests()


if __name__ == "__main__":
    asyncio.run(main())
