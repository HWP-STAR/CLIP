如何加载 pth 继续训练
python main.py --resume ./output/checkpoint_epoch10.pth
load_checkpoint（utils.py:31）会自动恢复：
model_state_dict  → 模型权重
optimizer_state_dict → AdamW 动量状态（学习率不丢失）
scheduler_state_dict → 已走的 step 数（warmup/cosine 接续正确）
epoch             → 从断点 epoch 继续
注意： resume 时 --epochs 需设为总 epoch 数（不是剩余 epoch）。例如之前训了 10 个 epoch 保存，resume 设置 --epochs 30 会从 epoch 10 继续到 30


 训练完成能做什么
训练完成后获得一个图文对齐的联合嵌入空间，核心能力是衡量图像和文本的语义相似度：
示例应用
应用	原理	使用方式
零样本分类	给一张图 + N 个类别文本描述，取相似度最高的类别	model.encode_image(img) 与 model.encode_text(["a dog", "a cat", ...]) 算余弦相似度
图文检索	输入文字搜最相关的图片，或输入图片搜最相关的描述	对候选集所有图文对算相似度，top-K
图像聚类	用 image_encoder 提取特征后聚类	features = model.encode_image(images)
多模态特征提取	提取图文特征用于下游任务（如 VQA、captioning）	冻住 CLIP 权重，接小分类头微调
代码示例（用训练好的模型做零样本分类）：
model = CLIP(...).to(device)
load_checkpoint(model, filename='checkpoint_epoch30.pth')
# 分类一张图
image = transform(Image.open('cat.jpg').convert('RGB')).unsqueeze(0).to(device)
texts = tokenizer.encode_batch(["a photo of a dog", "a photo of a cat", ...])
img_feat = model.encode_image(image)          # [1, d]
txt_feat = model.encode_text(texts)           # [N, d]
similarities = img_feat @ txt_feat.t()         # [1, N]
pred_class = similarities.argmax().item()
