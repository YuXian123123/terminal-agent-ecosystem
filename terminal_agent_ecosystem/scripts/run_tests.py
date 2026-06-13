#!/usr/bin/env python
"""测试运行脚本

运行所有测试并生成测试报告。
"""

import sys
import subprocess
import os
from pathlib import Path
from datetime import datetime


def run_tests(test_type: str = "all", generate_report: bool = True) -> bool:
    """运行测试

    Args:
        test_type: 测试类型，可选值: "unit", "integration", "e2e", "all"
        generate_report: 是否生成HTML报告

    Returns:
        测试是否全部通过
    """
    project_root = Path(__file__).parent.parent
    test_dir = project_root / "tests"
    report_dir = test_dir / "reports"

    # 确保报告目录存在
    report_dir.mkdir(parents=True, exist_ok=True)

    # 生成时间戳
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 构建pytest命令
    pytest_cmd = [
        "poetry", "run", "pytest",
        "-v",
        "--strict-markers",
        "--tb=short",
    ]

    # 根据测试类型添加参数
    if test_type == "unit":
        pytest_cmd.extend([str(test_dir / "unit")])
        report_file = report_dir / f"unit_test_report_{timestamp}.html"
    elif test_type == "integration":
        pytest_cmd.extend([str(test_dir / "integration")])
        report_file = report_dir / f"integration_test_report_{timestamp}.html"
    elif test_type == "e2e":
        pytest_cmd.extend([str(test_dir / "e2e")])
        report_file = report_dir / f"e2e_test_report_{timestamp}.html"
    else:  # all
        pytest_cmd.extend([str(test_dir)])
        report_file = report_dir / f"full_test_report_{timestamp}.html"

    # 添加报告生成参数
    if generate_report:
        pytest_cmd.extend([
            f"--html={report_file}",
            "--self-contained-html",
        ])

    # 添加覆盖率报告
    pytest_cmd.extend([
        "--cov=src",
        f"--cov-report=html:{report_dir / f'coverage_report_{timestamp}'}",
        "--cov-report=term-missing",
    ])

    print(f"运行 {test_type} 测试...")
    print(f"命令: {' '.join(pytest_cmd)}")
    print(f"报告文件: {report_file}")

    # 运行测试
    try:
        result = subprocess.run(pytest_cmd, cwd=project_root, check=False)
        success = result.returncode == 0

        if success:
            print(f"✅ 所有测试通过!")
        else:
            print(f"❌ 测试失败，返回码: {result.returncode}")

        # 打印报告文件信息
        if generate_report and report_file.exists():
            print(f"📊 测试报告已生成: {report_file}")
            print(f"📈 覆盖率报告: {report_dir / f'coverage_report_{timestamp}'}")

        return success

    except KeyboardInterrupt:
        print("\n⏹️ 测试被用户中断")
        return False
    except Exception as e:
        print(f"❌ 运行测试时发生错误: {e}")
        return False


def run_code_quality_checks() -> bool:
    """运行代码质量检查

    Returns:
        所有检查是否通过
    """
    project_root = Path(__file__).parent.parent
    print("运行代码质量检查...")

    checks = [
        ("black", ["poetry", "run", "black", "--check", "src/", "tests/"]),
        ("isort", ["poetry", "run", "isort", "--check-only", "src/", "tests/"]),
        ("mypy", ["poetry", "run", "mypy", "src/"]),
        ("flake8", ["poetry", "run", "flake8", "src/", "tests/"]),
    ]

    all_passed = True

    for check_name, cmd in checks:
        print(f"\n运行 {check_name}...")
        try:
            result = subprocess.run(cmd, cwd=project_root, capture_output=True, text=True)
            if result.returncode == 0:
                print(f"  ✅ {check_name} 通过")
            else:
                print(f"  ❌ {check_name} 失败")
                print(f"    输出: {result.stdout}")
                if result.stderr:
                    print(f"    错误: {result.stderr}")
                all_passed = False
        except Exception as e:
            print(f"  ❌ 运行 {check_name} 时发生错误: {e}")
            all_passed = False

    return all_passed


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="运行测试和代码质量检查")
    parser.add_argument(
        "--test-type",
        choices=["unit", "integration", "e2e", "all"],
        default="unit",
        help="要运行的测试类型",
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="不生成HTML报告",
    )
    parser.add_argument(
        "--quality",
        action="store_true",
        help="运行代码质量检查",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="运行完整检查（测试 + 代码质量）",
    )

    args = parser.parse_args()

    # 确定要运行哪些检查
    run_tests_flag = args.full or not args.quality
    run_quality_flag = args.full or args.quality

    print("=" * 60)
    print("终端多智能体生态系统 - 测试和质量检查")
    print("=" * 60)

    tests_passed = True
    quality_passed = True

    # 运行测试
    if run_tests_flag:
        tests_passed = run_tests(
            test_type=args.test_type,
            generate_report=not args.no_report,
        )

    # 运行代码质量检查
    if run_quality_flag:
        quality_passed = run_code_quality_checks()

    # 总结
    print("\n" + "=" * 60)
    print("检查结果总结:")
    print("=" * 60)

    if run_tests_flag:
        test_status = "✅ 通过" if tests_passed else "❌ 失败"
        print(f"测试: {test_status}")

    if run_quality_flag:
        quality_status = "✅ 通过" if quality_passed else "❌ 失败"
        print(f"代码质量: {quality_status}")

    # 最终状态
    all_passed = (not run_tests_flag or tests_passed) and (not run_quality_flag or quality_passed)

    if all_passed:
        print("\n🎉 所有检查通过!")
        sys.exit(0)
    else:
        print("\n⚠️  部分检查未通过，请查看详细输出")
        sys.exit(1)


if __name__ == "__main__":
    main()