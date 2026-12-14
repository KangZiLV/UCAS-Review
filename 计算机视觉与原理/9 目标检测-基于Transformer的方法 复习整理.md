# 第九章 目标检测 · 基于 Transformer 的方法复习整理

对应课件「DETR – DEtection TRansformer」到「DETR 后续改进」，PDF 第 129–153 页（页码为 PDF 页序）。

这一节讲的是目标检测里一条与 CNN 检测器不同的路线：不再依赖 anchor 和 NMS，而是用 Transformer 的编码器–解码器结构，把检测当作
**集合预测**
来做。课件按 DETR → Deformable DETR → DN-DETR → DINO 的顺序展开，后三者都是针对 DETR 的问题做的改进。

## 一、DETR：把检测变成集合预测

### 1. 两个要点

课件给出 DETR（DEtection TRansformer）的两个要点：

1. 它是一个
2. **无 anchor、无 NMS**
3.  的 Transformer 目标检测器；
4. 它的性能、推理时间和 Faster R-CNN 相当。

传统检测器要事先定义大量 anchor，再靠 NMS 去掉重复的框。DETR 直接输出固定数量的预测，预测之间通过一对一匹配来分工，从结构上避开了这两样组件。

### 2. 整体流程的四个阶段

课件把框架图用四种颜色拆成四块，正好对应四步：

1. **特征提取**：图像经 CNN backbone 得到一组图像特征；
2. **Transformer 编码**：特征与位置编码相加后进入编码器；
3. **Transformer 解码**：解码器同时接收编码结果和一组 object queries；
4. **预测回归框和类别**：解码器输出的每个向量各自经过一个 FFN（预测头），得到类别和框。

图中预测头的输出有两种：

**class, box**
（有物体）和 
**no object**
（没有物体）。

![DETR 整体框架：backbone、encoder、decoder、prediction heads 四个部分](images/ch09-detr-framework.png)

*图 1　从左到右依次是特征提取、Transformer 编码、Transformer 解码、预测头。看图时先找 object queries 进入解码器的位置，再看每个输出向量怎样各自接到一个 FFN。（课件第 129 页）*

### 3. 特征提取：图像怎样变成序列

原始图像为 $`3\times H_0\times W_0`$，经骨干网络后特征图尺寸为

```math
C\times H\times W,\qquad
C=2048,\quad H=\frac{H_0}{32},\quad W=\frac{W_0}{32}.
```

也就是长宽各缩小到原来的 1/32，通道数为 2048。接着把通道压缩到 256，得到 $`256\times H\times W`$，再展平成 $`256\times HW`$ 的序列。序列长度是 $`HW`$，每个位置是一个 256 维向量，正好是 Transformer 编码器的输入形式。

### 4. 位置编码

Transformer 本身不区分顺序，所以转成序列时必须保留图像的位置信息。课件的做法是生成**二维位置编码**：对于每个 $`HW`$ 向量，H 对应 sin 函数，W 对应 cos 函数。

```math
PE_{(pos,\,2i)}=
\sin\!\left(\frac{pos}{10000^{\,2i/d_{\text{model}}}}\right),
```

```math
PE_{(pos,\,2i+1)}=
\cos\!\left(\frac{pos}{10000^{\,2i/d_{\text{model}}}}\right).
```

### 5. 编码层：与原版 Transformer 的一处不同

编码层的输入是**特征序列、位置编码**。结构与标准 Transformer 编码器一致：一层多头自注意力接 Add & Norm，再接 FFN 接 Add & Norm，重复 $`N`$ 次。

课件特别指出与原版 Transformer 编码器不同的一点：
**v 中不含位置编码，仅 q、k 中加入位置编码**
。query 和 key 带上位置信息用来决定"看哪里"，value 保持纯图像内容，输出特征不会被位置编码混进去。

![DETR 编码层结构：多头自注意力、Add & Norm、FFN、Add & Norm](images/ch09-detr-encoder.png)

*图 2　图中 V、K、Q 三个输入里，只有 K 和 Q 前面的加号接了位置编码，V 是直接由 Image features 来的。（课件第 134 页）*

### 6. 解码层与 Object Queries

解码层的输入是
**编码后的特征序列、位置编码、object queries**
。结构上比编码器多一个注意力：object queries 先做一次自注意力，再与编码结果做一次交叉注意力，然后 FFN，同样重复若干层。

Object queries 的作用是：
**在编码后的序列特征中提取所需的图像特征**
，这部分特征用于物体的分类和回归。

![DETR 解码层结构：自注意力、交叉注意力、FFN](images/ch09-detr-decoder.png)

*图 3　Object queries 从最下方进入，先过自注意力，再过与编码结果交互的多头注意力（交叉注意力）。（课件第 135 页）*

Object queries 是 $`N\times256`$ 的
**可学习向量**
。$`N`$ 是预定义的物体数量，一般为 100。课件点明了这样设计的意义：预测数量被固定为 $`N`$ 个，
**限制了特征的数量，因此不需要 NMS 后处理**
。

### 7. 预测头与一对一匹配

每个 query 提取到的图像特征输入预测头（FFN），得到类别与回归框。

正负样本分配采用
**一对一匹配设计**
，用的是匈牙利最优匹配策略。课件的示意图里画了 5 个 query 对 3 个真实物体：每个真实物体恰好分到一个 query，剩下没分到的 query 指向一个特殊的 $`\varnothing`$ 类，表示"没有物体"。所以 query 数 $`N`$ 要大于真实物体数 $`m`$。

![一对一匹配示意图：5 个 query 对 3 个真实物体，多余的指向空类](images/ch09-detr-one-to-one-matching.png)

*图 4　每个 Ground-Truth 恰好分到一个 query，Query 3 和 Query 4 没有分到物体，被归到 $`\varnothing`$。（课件第 138 页）*

### 8. 匹配 cost 怎样构造

匈牙利匹配策略的做法是
**构造匹配 cost，选取 cost 最低的分配方案**
。课件把 cost 拆成两项来讲。

**分类 cost** 
是下面这一项：

```math
-\mathbb{1}_{\{c_i\neq\varnothing\}}\,\hat p_{\sigma(i)}(c_i)
```

当预测与真实物体的匹配概率 $`\hat p_{\sigma(i)}(c_i)`$ 越大时，分类 cost 越小；为 $`\varnothing`$ 时，cost 为 0。

**回归 cost** 
是另一项：

```math
\mathbb{1}_{\{c_i\neq\varnothing\}}\,
\mathcal L_{\text{box}}\bigl(b_i,\hat b_{\sigma(i)}\bigr),
```

其中

```math
\mathcal L_{\text{box}}=
\lambda_{\text{iou}}\mathcal L_{\text{iou}}\bigl(b_i,\hat b_{\sigma(i)}\bigr)
+\lambda_{L1}\lVert b_i-\hat b_{\sigma(i)}\rVert_1 .
```

回归 cost 由两部分组成：
**中心坐标的 L1 距离**
和
**框之间的交并比（IoU）**
；为 $`\varnothing`$ 时，cost 为 0。$`\hat b_{\sigma(i)}`$ 是直接预测的中心点坐标和距离。

### 9. 训练中的现象

课件用一张训练过程的图说明：queries 训练初期
**抖动明显**
，Ground-Truth 和 query 的对应关系不断变化。这是后面 DN-DETR 要解决的问题。

![训练过程中 query 与 Ground-Truth 的对应关系不断变化](images/ch09-detr-query-jitter.png)

*图 5　同一张图上，query 框（Qu.12、Qu.19）与真实框（Gt.0、Gt.1）反复重新配对，这就是"抖动"。（课件第 141 页）*

## 二、Deformable DETR：让注意力只看向少数位置

### 1. DETR 的两个缺陷与原因

课件先列缺陷：

1. 收敛速度太慢；
2. 无法处理高分辨率的图片。

再给原因：

1. 注意力权重初始化相同，而需要关注的位置应该是稀疏的；
2. Transformer 结构在像素特征上的计算开销是平方级的。

### 2. 网络框架

框架与 DETR 保持一致：图像特征通过 backbone，再经过编码层和解码层，最后经过预测头部得到分类和回归框坐标。区别在注意力，图例里标了三种：

| 位置 | 注意力类型 |
| --- | --- |
| 编码器 | 多尺度可变形自注意力（Multi-scale Deformable Self-Attention） |
| 解码器（与编码结果交互） | 多尺度可变形交叉注意力（Multi-scale Deformable Cross-Attention） |
| 解码器（query 之间） | 普通 Transformer 自注意力 |

图中编码器和解码器各堆叠 4 层，并且用的是多尺度特征图。

![Deformable DETR 网络框架](images/ch09-deformable-detr-framework.png)

*图 6　左上角图例对应上表三种注意力。紫色三角形和红点表示注意力只落在特征图上的少数采样点。（课件第 143 页）*

### 3. 其余三项设计

- **Iterative bounding box refinement**：相较于 DETR 直接预测 box 的坐标，Deformable DETR 每层 decoder 改为**预测 box 的偏移**（和 CNN 检测器类似），并不断 refine 调整 box。
- **Two stage**：在每层 decoder 生成的 box 中，**选取置信度最高的几个 box** 送入下一层 decoder，而不是将每层 decoder 的输出直接输入下一层。
- **Query 初始化**：直接利用 Transformer 编码后的图像特征初始化 query，而不使用随机初始化。

## 三、DN-DETR（Query DeNoising）

### 1. 目标与效果

课件的 AP–epoch 曲线给出三者的结果：

| 方法 | AP |
| --- | --- |
| DN-Deformable-DETR | 48.6 |
| Deformable DETR | 45.3 |
| DETR | 43.6 |

![DN-DETR、Deformable DETR、DETR 的 AP 随训练 epoch 变化曲线](images/ch09-dn-detr-ap-curve.png)

*图 7　蓝线（DN-Deformable-DETR）在约 50 个 epoch 就收敛到 48.6，红线（DETR）到 500 个 epoch 才到 43.6。（课件第 145 页）*

DN-DETR 的两点贡献是：系统分析 DETR 收敛缓慢的原因；显著加快 DETR 类算法收敛并提升性能。

### 2. 收敛慢的根源：匹配不稳定

原因是**匈牙利匹配算法的不稳定**。Ground-Truth 与 query 的对应关系不断变化，导致学习缓慢。课件举的例子是：Qu.19 开始匹配到 Gt.0，而后才匹配到 Gt.1。

### 3. DeNoising Training

DN-DETR 的做法是添加一个**重建任务**：跳过不稳定的匹配，直接学习重建 Ground-Truth，来辅助 box 的学习。

课件的图把解码器的工作分成两部分：

- **Denoising part**：输入是加噪的 box 和 label（noised boxes & labels），分成若干 denoising group，每组配一个 reconstruction loss；
- **Matching part**：输入是 learned anchors + unknown label，用 Hungarian loss。

两部分之间用 attention mask 隔开，各 denoising group 之间也互相屏蔽，右边的 attention mask 矩阵画的就是这种分块遮挡的关系。

![DN-DETR 的 DeNoising Training 结构与 attention mask](images/ch09-dn-detr-denoising-training.png)

*图 8　左边是编码器，中间是 Denoising part（带噪的 box 和 label，各配一个 reconstruction loss），右边是 Matching part（learned anchors，Hungarian loss）。红叉表示被 attention mask 挡住。（课件第 147 页）*

### 4. 噪声怎么加

把 Ground-Truth（box、label）添加噪声作为重建输入：

- **label noise**：将真实的 label 替换为其他的 label（对应正负类别）；
- **box noise**：对 box 进行中心点漂移和框的缩放（对应 L1 和 IoU）。

### 5. 为什么说它像自监督预训练

课件引用旷视科技张翔宇（ResNet 作者之一）的解释：检测任务可以类比 image domain 到 box domain 的机器翻译问题。在 ImageNet 上预训练的 backbone 让模型有了较好的 image domain 预训练模型，但 **box domain 没有预训练**，只能利用 image-box pair 在训练过程中监督学习。DN-DETR 利用 GT 生成 noisy query，相当于在 box domain 构造了一个**自监督 task**，来缓解 box domain 没有预训练的缺陷。

### 6. 把 Query 显式写成位置信息

课件用三张图对比 DETR 之后方法的一个共同思路：**把 query 显式建模为位置信息（框、参考点）来加快训练**。

| 方法 | Query 的形式 |
| --- | --- |
| (a) DETR | 只是可学习向量 |
| (b) Conditional DETR | 带上参考点 $`(x,y)`$ |
| (c) DAB-DETR | 可学习 anchor $`(x,y,w,h)`$，并用宽度、高度调制交叉注意力 |

![DETR、Conditional DETR、DAB-DETR 三种 query 形式对比](images/ch09-query-as-position.png)

*图 9　红框标出的是三者的差别：DETR 的 query 没有位置信息，Conditional DETR 加了参考点，DAB-DETR 进一步加上宽高。（课件第 148 页）*

## 四、DINO：把前面的工作整合起来

### 1. 定位与结果

DINO **整合了 DETR 相关的多项工作**，检测性能超过 CNN 检测器。课件给了两张图：

![DINO 与其他检测器的 AP–epoch 曲线、模型规模–AP 对比](images/ch09-dino-results.png)

*图 10　左图是 val2017 上的 AP 随训练 epoch 变化，右图是 test-dev 上的 AP 随模型规模变化。（课件第 151 页）*

- **AP–epoch 图（左）**：DINO 在 24 个 epoch 就达到约 51 AP，高于 50 个 epoch 的 DN-DETR（约 48.6），而原始 DETR 用了 500 个 epoch；
- **模型规模–AP 图（右）**：DINO 的模型规模约 284M，AP 约 63.3；SwinV2-G 的规模约 3000M，AP 约 63.0。也就是说 DINO 用约十分之一的规模取得了略高的精度。

### 2. 网络架构

整体流程与前作 Deformable DETR 保持一致，图中标注了下面几个部分：

- **多尺度编码**：多尺度特征与位置编码展平后送入编码器；
- **Transformer 编码器**：Encoder Layers × N；
- **Query 初始化**：通过 Query Selection 从编码结果中选出初始 query；
- **Transformer 解码器**：Decoder Layers × M，输入包括可学习的内容 query（Learnable Content Queries）、初始 anchor（Init Anchors）和 GT+Noise（带噪 GT）；
- **二分图匹配**：Matching，区分正负样本，并标注了 CDN。

![DINO 网络架构](images/ch09-dino-architecture.png)

*图 11　从左到右：多尺度特征展平后进编码器，Query Selection 初始化 query，解码器接收内容 query、初始 anchor 和 GT+Noise，最后做二分图匹配。（课件第 152 页）*

## 五、DETR 后续改进

1. **Co-DETR**：最新的 SOTA；
2. **RT-DETR**：对标 YOLO；
3. **LW-DETR**：在 RT-DETR 基础上进一步提升速度和性能。

## 六、必背清单

1. **DETR 两个要点**：无 anchor、无 NMS；性能与推理时间和 Faster R-CNN 相当。
2. **四个阶段**：特征提取 → Transformer 编码 → Transformer 解码 → 预测回归框和类别。
3. **尺寸变换**：$`3\times H_0\times W_0\to 2048\times H\times W`$（$`H=H_0/32`$，$`W=W_0/32`$）$`\to 256\times H\times W\to`$ 序列 $`256\times HW`$。
4. **位置编码**：二维，H 方向 sin、W 方向 cos。
5. **编码层与原版 Transformer 的区别**：v 不加位置编码，仅 q、k 加。
6. **Object Queries**：$`N\times256`$ 可学习向量，$`N`$ 一般为 100；固定预测数量，所以不需要 NMS。
7. **一对一匹配**：query 数 $`N`$ 大于真实物体数 $`m`$，多余 query 归为 $`\varnothing`$ 类。
8. **匈牙利 cost**：分类项 + 回归项；回归项是中心坐标 L1 距离加 IoU；为 $`\varnothing`$ 时 cost 为 0。
9. **DETR 的两个缺陷**：收敛慢、无法处理高分辨率图；原因：注意力初始化相同而应关注的位置稀疏、像素特征上平方级计算开销。
10. **Deformable DETR 三项设计**：迭代框精修（预测偏移）、two stage（选置信度最高的框）、用编码后的图像特征初始化 query。
11. **DN-DETR**：收敛慢的根源是匈牙利匹配不稳定；解决办法是加重建任务，用带噪 GT（label noise、box noise）作为输入，配 attention mask。
12. **DINO**：整合 DETR 相关工作，流程与 Deformable DETR 一致，多了 Query Selection、初始 anchor、GT+Noise（CDN）。
