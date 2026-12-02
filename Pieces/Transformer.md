![](assets/Pasted%20image%2020261202180520.png)
# Self Attention
在**自注意力计算**之前，要将编码器的输入向量（即词的特征表示）通过线性映射转换成三个新的向量，查询向量（Query）、键向量（Key）、值向量（Value）。
$$
Q = XW_Q, \quad K = XW_K, \quad V = XW_V
$$
![](assets/Pasted%20image%2020261202191607.png)



# References:
1. [Attention is all you need](https://arxiv.org/pdf/2010.11929)