# 终端多智能体生态系统

一个**架构分明**的终端多智能体系统，专注于数据处理专家智能体的开发，采用增量开发和测试驱动的开发策略。

## 📁 项目结构（架构分明）

```
D:\ai_001\terminal_agent_ecosystem\
├── src/                          # 源代码
│   ├── core/                     # 核心框架
│   │   ├── __init__.py
│   │   ├── types.py             # 类型定义
│   │   ├── agent_base.py        # 智能体基类
│   │   └── event_bus.py         # 事件总线
│   ├── agents/                  # 专家智能体
│   │   └── data_agent/          # 数据处理专家（第一阶段）
│   │       ├── core/            # 核心功能
│   │       │   ├── __init__.py
│   │       │   ├── reader.py    # 数据读取器
│   │       │   ├── cleaner.py   # 数据清洗器
│   │       │   ├── analyzer.py  # 数据分析器
│   │       │   └── visualizer.py # 数据可视化器
│   │       ├── formats/         # 格式处理器
│   │       │   ├── __init__.py
│   │       │   ├── csv_handler.py
│   │       │   ├── json_handler.py
│   │       │   ├── excel_handler.py
│   │       │   └── text_handler.py
│   │       ├── utils/           # 工具函数
│   │       │   ├── __init__.py
│   │       │   ├── validator.py
│   │       │   └── formatter.py
│   │       └── interfaces/      # 接口定义
│   │           ├── __init__.py
│   │           └── agent_interface.py
│   └── cli/                     # 命令行界面
│       ├── __init__.py
│       ├── main.py
│       └── commands.py
├── tests/                       # 测试文件夹（完整）
│   ├── unit/                    # 单元测试
│   │   ├── core/               # 核心框架测试
│   │   ├── agents/             # 智能体测试
│   │   └── cli/                # CLI测试
│   ├── integration/             # 集成测试
│   ├── e2e/                    # 端到端测试
│   └── reports/                # 测试报告
├── config/                      # 配置文件夹
│   ├── environments/           # 环境配置
│   │   ├── development.yaml
│   │   ├── testing.yaml
│   │   └── production.yaml
│   └── test_data/              # 测试数据
│       ├── sample.csv
│       ├── sample.json
│       └── sample.xlsx
├── docs/                       # 文档
│   ├── api/                    # API文档
│   └── user_guide/             # 用户指南
├── examples/                   # 使用示例
├── scripts/                    # 脚本文件
├── logs/                       # 日志文件
├── pyproject.toml             # 项目配置
├── README.md                  # 项目文档
└── .gitignore                 # Git忽略文件
```

## 🎯 核心设计原则

### 1. 架构分明
- **模块化设计**：每个模块职责单一
- **清晰的分层**：core → agents → cli
- **依赖倒置**：高层模块不依赖低层模块

### 2. 测试驱动
- **测试文件夹完整**：unit/integration/e2e/reports
- **测试报告真实**：每次测试生成详细的HTML报告
- **测试数据独立**：config/test_data目录管理测试数据

### 3. 增量开发
- **第一阶段**：数据处理专家智能体（当前）
- **第二阶段**：对话理解 + 文件操作专家
- **第三阶段**：系统管理专家
- **第四阶段**：代码生成专家
- **第五阶段**：网络操作专家 + 系统集成

## 🚀 第一阶段：数据处理专家智能体

### 核心能力
- ✅ **训练数据不挑食**：支持CSV、JSON、Excel、文本格式
- ✅ **数据清洗**：去重、缺失值处理、格式标准化
- ✅ **数据分析**：描述性统计、相关性分析、聚合计算
- ✅ **数据可视化**：图表生成、报告输出

### 技术栈
- **语言**：Python 3.9+
- **框架**：Poetry（依赖管理）
- **数据处理**：Pandas, NumPy
- **测试框架**：pytest + pytest-html
- **代码质量**：black, isort, mypy, flake8

## 📋 开发规范

### 代码规范
```bash
# 代码格式化
poetry run black src/ tests/
poetry run isort src/ tests/

# 类型检查
poetry run mypy src/

# 代码质量检查
poetry run flake8 src/ tests/
```

### 测试规范
```bash
# 运行单元测试
poetry run pytest tests/unit/ -v --html=tests/reports/unit_report.html

# 运行集成测试
poetry run pytest tests/integration/ -v --html=tests/reports/integration_report.html

# 运行所有测试并生成覆盖率报告
poetry run pytest --cov=src --cov-report=html:tests/reports/coverage_report.html
```

### 提交规范
```
feat: 添加CSV文件读取功能
fix: 修复JSON解析错误
test: 添加数据清洗单元测试
docs: 更新README文档
refactor: 重构数据读取器接口
```

## 🛠️ 快速开始

### 环境设置
```bash
# 1. 克隆项目
git clone <repository-url>
cd terminal_agent_ecosystem

# 2. 安装依赖
poetry install

# 3. 激活虚拟环境
poetry shell

# 4. 运行开发环境检查
./scripts/check_environment.py
```

### 开发工作流
```bash
# 1. 创建功能分支
git checkout -b feat/data-reading

# 2. 实现功能并编写测试
# 3. 运行测试确保通过
poetry run pytest tests/unit/agents/data_agent/ -v

# 4. 生成测试报告
poetry run pytest tests/unit/agents/data_agent/ --html=tests/reports/data_agent_unit_report.html

# 5. 代码质量检查
./scripts/quality_check.py

# 6. 提交代码
git add .
git commit -m "feat: 添加CSV文件读取功能"
git push origin feat/data-reading
```

## 📊 测试报告要求

### 单元测试报告
- **位置**：`tests/reports/unit_report.html`
- **内容**：测试用例、通过率、失败原因、执行时间
- **真实性**：使用真实测试数据和场景

### 集成测试报告
- **位置**：`tests/reports/integration_report.html`
- **内容**：模块集成情况、数据流验证、错误处理
- **真实性**：模拟真实用户场景

### 覆盖率报告
- **位置**：`tests/reports/coverage_report.html`
- **要求**：总体覆盖率 > 80%，核心模块 > 90%

## 📁 配置文件管理

### 环境配置
```yaml
# config/environments/development.yaml
database:
  host: localhost
  port: 5432
  
logging:
  level: DEBUG
  format: json

data_agent:
  max_file_size_mb: 100
  supported_formats: [csv, json, excel, text]
```

### 测试配置
```yaml
# config/environments/testing.yaml
database:
  host: test.localhost
  port: 5432
  
testing:
  use_mocks: true
  generate_reports: true
  report_dir: tests/reports/
```

## 🔍 质量保证

### 自动化检查
```bash
# 运行完整质量检查
./scripts/full_check.py

# 生成质量报告
./scripts/generate_quality_report.py
```

### 持续集成
```yaml
# .github/workflows/ci.yml
name: CI
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - uses: actions/setup-python@v4
      - run: poetry install
      - run: poetry run pytest --cov=src --cov-report=xml
      - uses: codecov/codecov-action@v3
```

## 📈 项目状态

### 当前阶段：第一阶段 - 数据处理专家智能体
- [ ] 项目结构搭建 ✅
- [ ] 核心框架实现
- [ ] 数据读取功能
- [ ] 数据清洗功能
- [ ] 数据分析功能
- [ ] 测试套件完善
- [ ] 文档编写

### 里程碑
- **M1**：完成数据读取功能 + 单元测试
- **M2**：完成数据清洗功能 + 集成测试
- **M3**：完成数据分析功能 + 端到端测试
- **M4**：项目文档和示例完善

## 📞 支持与贡献

### 报告问题
1. 查看现有问题：[Issues](link-to-issues)
2. 创建新问题：提供复现步骤和错误日志
3. 添加标签：bug/feature/enhancement

### 贡献代码
1. Fork 项目
2. 创建功能分支
3. 编写代码和测试
4. 提交Pull Request
5. 等待代码审查

### 文档贡献
1. 更新API文档
2. 添加使用示例
3. 完善用户指南
4. 翻译文档

---

**项目位置**：`D:\ai_001\terminal_agent_ecosystem`

**开发状态**：第一阶段进行中 - 数据处理专家智能体

**质量目标**：架构分明、测试完整、文档齐全