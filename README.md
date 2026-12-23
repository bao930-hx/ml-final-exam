# 图文多模态特征的可回收垃圾判别（sklearn 线性 SVM 与自编 SVM 对比）

《机器学习》期末作业 · 学号 202430906101 · 姓名 包海欣 · 班级 大数据管理与应用

---

## 一、任务与数据

- **任务类型**：二分类。判断一件垃圾是否属于可回收物。
- **标签定义**：`cardboard`（纸板）、`glass`（玻璃）、`metal`（金属）、`paper`（纸张）、`plastic`（塑料）记为 `1`（可回收）；`trash`（其他垃圾）记为 `0`。
- **数据来源**：Kaggle 公开数据集 TrashNet-balanced（`sumn2u/trashnet-balance`），共 3600 张图片，6 个类别各 600 张。每张 `.jpg` 配一个同名 `.txt`，内容为该图的标注信息（类别编号与检测框坐标），本实验将其作为文本模态输入。
- **标签分布**：原始数据为 3000 : 600，正负严重不均衡。为消除类别偏置，对正负类各随机抽取 400 条，得到 800 条均衡样本（随机种子 42）。
- **数据划分**：按 8 : 2 分层划分，训练集 640 条、测试集 160 条，保证两侧正负比例一致。

## 二、特征构建与预处理

| 模态 | 处理方式 | 维度 |
| --- | --- | --- |
| 图像 | OpenCV 读取 → RGB → 缩放至 64×64 → 除以 255 归一化 → 展平 | 12 288 |
| 文本 | 同名 `.txt` 内容做 TF-IDF（`max_features=300`, 英文停用词） | 300 |
| 融合 | 图像特征与文本特征按列拼接（早期融合） | 12 588 |
| 降维 | `StandardScaler` 标准化后 `PCA(n_components=200)` | 200 |

预处理必要性：图像像素取值范围大且各维尺度一致但方差差异明显，不做标准化会让 PCA 主成分被高方差方向主导；12 588 维特征相对 640 条训练样本极易过拟合，PCA 降到 200 维既是降维也是正则化。

## 三、模型与主要结果

| 实验 | 设置 | 测试集准确率 |
| --- | --- | --- |
| sklearn 线性 SVM | `LinearSVC(loss="hinge", C=0.2, max_iter=50000)` | **0.7375** |
| 自编线性 SVM | hinge 损失 + L2 正则，单样本次梯度下降（Pegasos 形式），`C=0.2, lr=1e-3, 3000` 轮 | **0.7000** |
| 5 折交叉验证 | 与 sklearn 版本同配置 | 0.7203 ± 0.0549 |

消融实验（同一划分、同一分类器）：

| 输入特征 | 准确率 |
| --- | --- |
| 仅图像特征 | 0.7063 |
| 仅文本特征 | 0.5687 |
| 图像 + 文本融合 | **0.7375** |

结论：文本模态单独使用信息量有限，但与图像融合后较纯图像提升约 3 个百分点，说明标注文本对判别有补充作用；自编 SVM 与 sklearn 相差约 3.8 个百分点，差距主要来自优化精度（sklearn 使用 liblinear 的对偶坐标下降，自编版本为固定学习率的次梯度下降，收敛更慢）。

## 四、聚类实验

自编 K-Medoids（k=2，随机种子 0，欧氏距离），在 PCA 特征上迭代更新中心点，最终总代价 54 432.1088，中心点样本下标为 350 与 349。

## 五、仓库结构

```
ml-final-exam/
├─ exp_trash_svm_multimodal.ipynb   # 主实验：数据加载、预处理、sklearn SVM、自编 SVM、学习曲线、消融、K-Medoids
├─ figures/                          # 实验输出图
│  ├─ cm_sklearn.png                 # sklearn SVM 混淆矩阵
│  ├─ cm_my_svm.png                  # 自编 SVM 混淆矩阵
│  ├─ learning_curve.png             # 学习曲线
│  └─ ablation.png                   # 消融实验对比
├─ docs/
│  ├─ 机器学习期末报告_202430906101_包海欣.docx   # 研究论文（报告）
│  └─ 代码清单.docx                                # 代码清单与说明
└─ README.md
```

数据集较大（约 74 MB，7207 个文件），未直接放入仓库，已作为 Release 附件提供：`trashnet_multimodal_3600.zip`，下载解压后即得 `data/` 目录。

```
data/
├─ cardboard/   ├─ glass/    ├─ metal/
├─ paper/       ├─ plastic/  └─ trash/    # 每类 600 张 .jpg + 600 个同名 .txt
```

## 六、运行方式

- **环境**：Python 3.11；依赖 `numpy`、`pandas`、`opencv-python`、`scikit-learn`、`matplotlib`、`seaborn`
- **安装**：
  ```bash
  pip install numpy pandas opencv-python scikit-learn matplotlib seaborn
  ```
- **步骤**：
  1. 下载 Release 中的 `trashnet_multimodal_3600.zip`，解压到仓库根目录，得到 `data/`；
  2. 打开 `exp_trash_svm_multimodal.ipynb`，把第 1 个单元中的 `DATA_ROOT` 改为本地 `data` 目录的绝对路径；
  3. 从上到下依次运行，图片自动保存到 `figures/`。

## 七、结果图

![sklearn SVM 混淆矩阵](figures/cm_sklearn.png)
![自编 SVM 混淆矩阵](figures/cm_my_svm.png)
![学习曲线](figures/learning_curve.png)
![消融实验](figures/ablation.png)

## 八、说明

代码与分析均为本人独立完成；所用 TrashNet-balanced 数据集来自 Kaggle 公开资源（`sumn2u/trashnet-balance`），`sklearn` 仅用于对照实验与评估，SVM 与 K-Medoids 的核心算法为自编实现。
