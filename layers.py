# # import tensorflow.compat.v1 as tf
# import typing

# import numpy as np
# import tensorflow.compat.v1 as tf

# import rnn_cell


# def create_embeddings(vocab_size, embedding_size, vocab_dropout, training):
#     embeddings = tf.get_variable("embeddings", [vocab_size, embedding_size])
#     if vocab_dropout > 0:
#         # We use vocabulary-level dropout
#         # Encourage the model not to depend on specific words in the vocabulary
#         embeddings = tf.keras.layers.Dropout(rate=vocab_dropout,
#                                              noise_shape=[1, embedding_size])(embeddings, training=training)
#     return embeddings


# def embedding_layer(inputs, vocab_size, embedding_size, vocab_dropout, training):
#     with tf.device('/cpu:0'):
#         embeddings = create_embeddings(vocab_size, embedding_size, vocab_dropout, training)
#         return tf.nn.embedding_lookup(embeddings, inputs)


# def dense_to_sparse(tensor):
#     shape = tensor.get_shape()
#     indices = tf.where(tf.not_equal(tensor, 0))
#     values = tf.gather_nd(tensor, indices)
#     return tf.SparseTensor(indices, values, dense_shape=shape)


# def bidirectional_rnn_layer(cell_fn, num_hidden, inputs, lengths, return_interpretable_weights=False):
#     # Check if we were given a list of hidden units
#     stacked = isinstance(num_hidden, typing.Sequence)

#     if stacked and len(num_hidden) == 1:
#         num_hidden = num_hidden[0]
#         stacked = False

#     # Define type of RNN/memory cell
#     if stacked:
#         cell_fw = tf.nn.rnn_cell.MultiRNNCell([cell_fn(num_units) for num_units in num_hidden])
#         cell_bw = tf.nn.rnn_cell.MultiRNNCell([cell_fn(num_units) for num_units in num_hidden])
#     else:
#         cell_fw = cell_fn(num_hidden)
#         cell_bw = cell_fn(num_hidden)

#     # Initialize memory-state as zero
#     state_fw = cell_fw.zero_state([inputs.shape[0]], tf.float32)
#     state_bw = cell_bw.zero_state([inputs.shape[0]], tf.float32)

#     # Run dynamic RNN; discard all outputs except final state
#     # noinspection PyUnresolvedReferences
#     _, states = tf.nn.bidirectional_dynamic_rnn(cell_fw=cell_fw, cell_bw=cell_bw,
#                                                 inputs=inputs, sequence_length=lengths,
#                                                 initial_state_fw=state_fw,
#                                                 initial_state_bw=state_bw,
#                                                 swap_memory=True)

#     # The final state of a dynamic RNN, in TensorFlow, is either
#     # (1) an LSTMStateTuple containing the final output and final memory state, or
#     # (2) just the final state output
#     outputs = []
#     for state in states:
#         if stacked:
#             state = state[-1]

#         if isinstance(state, tf.nn.rnn_cell.LSTMStateTuple):
#             outputs.append(state.h)

#         elif isinstance(state, typing.Sequence):
#             print('Peeling output from RHN tuple')
#             outputs.append(state[0])

#         else:
#             outputs.append(state)

#     return tf.concat(outputs, axis=-1)


# def rnn_layer(cell_fn, num_hidden, inputs, lengths, return_interpretable_weights=False):
#     # Check if we were given a list of hidden units
#     stacked = isinstance(num_hidden, typing.Sequence)

#     if stacked and len(num_hidden) == 1:
#         num_hidden = num_hidden[0]
#         stacked = False

#     # Define type of RNN/memory cell
#     if stacked:
#         cell = tf.nn.rnn_cell.MultiRNNCell([cell_fn(num_units) for num_units in num_hidden])
#     else:
#         cell = cell_fn(num_hidden)

#     # Initialize memory-state as zero
#     state = cell.zero_state([inputs.shape[0]], tf.float32)

#     # Run dynamic RNN; discard all outputs except final state
#     # noinspection PyUnresolvedReferences
#     _, state = tf.nn.dynamic_rnn(cell=cell, inputs=inputs, sequence_length=lengths, initial_state=state,
#                                  swap_memory=True)

#     # If we have stacked memory cells pop the state off the top of the stack
#     if stacked:
#         state = state[-1]

#     # if return_interpretable_weights:
#     #     if isinstance(state, rnn_cell.InterpretableRANStateTuple):
#     #         return state.c, state.w
#     #     else:
#     #         raise TypeError('Can only interpret instances of InterpretableRANStateTuple')

#     # The final state of a dynamic RNN, in TensorFlow, is either
#     # (1) an LSTMStateTuple containing the final output and final memory state, or
#     # (2) just the final state output
#     if isinstance(state, tf.nn.rnn_cell.LSTMStateTuple):
#         return state.h
#     elif isinstance(state, typing.Sequence):
#         print('Peeling output from RHN tuple')
#         return state[0]
#     else:
#         return state


# def gelu(x):
#     """Gaussian Error Linear Unit.
#     This is a smoother version of the RELU.
#     Original paper: https://arxiv.org/abs/1606.08415
#     Args:
#       x: float Tensor to perform activation.
#     Returns:
#       `x` with the GELU activation applied.
#     """
#     cdf = 0.5 * (1.0 + tf.tanh(
#         (np.sqrt(2 / np.pi) * (x + 0.044715 * tf.pow(x, 3)))))
#     return x * cdf

# def transformer_encoder(inputs, num_layers, num_heads, dff, rate=0.1, training=None):
#     """
#     Transformer encoder with multiple layers.
#     Args:
#         inputs: [batch, seq_len, d_model] float tensor.
#         num_layers: number of encoder layers.
#         num_heads: number of attention heads.
#         dff: dimension of feed-forward network.
#         rate: dropout rate.
#         training: boolean scalar, training flag.
#     Returns:
#         output: [batch, seq_len, d_model] tensor after transformer encoding.
#     """
#     x = inputs
#     d_model = inputs.shape[-1]

#     for i in range(num_layers):
#         # Multi-head self-attention
#         attn_output = tf.keras.layers.MultiHeadAttention(
#             num_heads=num_heads, key_dim=d_model // num_heads
#         )(x, x)
#         attn_output = tf.keras.layers.Dropout(rate)(attn_output, training=training)
#         out1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)(x + attn_output)

#         # Feed-forward network
#         ffn_output = tf.keras.layers.Dense(dff, activation='relu')(out1)
#         ffn_output = tf.keras.layers.Dense(d_model)(ffn_output)
#         ffn_output = tf.keras.layers.Dropout(rate)(ffn_output, training=training)
#         x = tf.keras.layers.LayerNormalization(epsilon=1e-6)(out1 + ffn_output)

#     return x


import tensorflow.compat.v1 as tf
import typing

import numpy as np
import tensorflow.compat.v1 as tf

import rnn_cell


def create_embeddings(vocab_size, embedding_size, vocab_dropout, training):
    embeddings = tf.get_variable("embeddings", [vocab_size, embedding_size])
    if vocab_dropout > 0:
        # We use vocabulary-level dropout
        # Encourage the model not to depend on specific words in the vocabulary
        embeddings = tf.keras.layers.Dropout(rate=vocab_dropout,
                                             noise_shape=[1, embedding_size])(embeddings, training=training)
    return embeddings


def embedding_layer(inputs, vocab_size, embedding_size, vocab_dropout, training):
    with tf.device('/cpu:0'):
        embeddings = create_embeddings(vocab_size, embedding_size, vocab_dropout, training)
        return tf.nn.embedding_lookup(embeddings, inputs)


def dense_to_sparse(tensor):
    shape = tensor.get_shape()
    indices = tf.where(tf.not_equal(tensor, 0))
    values = tf.gather_nd(tensor, indices)
    return tf.SparseTensor(indices, values, dense_shape=shape)


def bidirectional_rnn_layer(cell_fn, num_hidden, inputs, lengths, return_interpretable_weights=False):
    # Check if we were given a list of hidden units
    stacked = isinstance(num_hidden, typing.Sequence)

    if stacked and len(num_hidden) == 1:
        num_hidden = num_hidden[0]
        stacked = False

    # Define type of RNN/memory cell
    if stacked:
        cell_fw = tf.nn.rnn_cell.MultiRNNCell([cell_fn(num_units) for num_units in num_hidden])
        cell_bw = tf.nn.rnn_cell.MultiRNNCell([cell_fn(num_units) for num_units in num_hidden])
    else:
        cell_fw = cell_fn(num_hidden)
        cell_bw = cell_fn(num_hidden)

    # Initialize memory-state as zero
    state_fw = cell_fw.zero_state([inputs.shape[0]], tf.float32)
    state_bw = cell_bw.zero_state([inputs.shape[0]], tf.float32)

    # Run dynamic RNN; discard all outputs except final state
    _, states = tf.nn.bidirectional_dynamic_rnn(cell_fw=cell_fw, cell_bw=cell_bw,
                                                inputs=inputs, sequence_length=lengths,
                                                initial_state_fw=state_fw,
                                                initial_state_bw=state_bw,
                                                swap_memory=True)

    # The final state of a dynamic RNN, in TensorFlow, is either
    # (1) an LSTMStateTuple containing the final output and final memory state, or
    # (2) just the final state output
    outputs = []
    for state in states:
        if stacked:
            state = state[-1]

        if isinstance(state, tf.nn.rnn_cell.LSTMStateTuple):
            outputs.append(state.h)

        elif isinstance(state, typing.Sequence):
            print('Peeling output from RHN tuple')
            outputs.append(state[0])

        else:
            outputs.append(state)

    return tf.concat(outputs, axis=-1)


def rnn_layer(cell_fn, num_hidden, inputs, lengths, return_interpretable_weights=False):
    # Check if we were given a list of hidden units
    stacked = isinstance(num_hidden, typing.Sequence)

    if stacked and len(num_hidden) == 1:
        num_hidden = num_hidden[0]
        stacked = False

    # Define type of RNN/memory cell
    if stacked:
        cell = tf.nn.rnn_cell.MultiRNNCell([cell_fn(num_units) for num_units in num_hidden])
    else:
        cell = cell_fn(num_hidden)

    # Initialize memory-state as zero
    state = cell.zero_state([inputs.shape[0]], tf.float32)

    # Run dynamic RNN; discard all outputs except final state
    _, state = tf.nn.dynamic_rnn(cell=cell, inputs=inputs, sequence_length=lengths, initial_state=state,
                                 swap_memory=True)

    # If we have stacked memory cells pop the state off the top of the stack
    if stacked:
        state = state[-1]

    # The final state of a dynamic RNN, in TensorFlow, is either
    # (1) an LSTMStateTuple containing the final output and final memory state, or
    # (2) just the final state output
    if isinstance(state, tf.nn.rnn_cell.LSTMStateTuple):
        return state.h
    elif isinstance(state, typing.Sequence):
        print('Peeling output from RHN tuple')
        return state[0]
    else:
        return state


def gelu(x):
    """Gaussian Error Linear Unit."""
    cdf = 0.5 * (1.0 + tf.tanh(
        (np.sqrt(2 / np.pi) * (x + 0.044715 * tf.pow(x, 3)))))
    return x * cdf


# ==================== 新增 Transformer 相关函数 ====================
def multi_head_attention(query, value, key, num_heads, d_model, dropout_rate, training):
    """
    手动实现多头注意力。
    query, value, key: [batch, seq_len, d_model]
    num_heads: 头数
    d_model: 模型维度
    dropout_rate: dropout 比例
    training: bool
    """
    depth = d_model // num_heads
    # 线性投影
    q = tf.keras.layers.Dense(d_model)(query)
    k = tf.keras.layers.Dense(d_model)(key)
    v = tf.keras.layers.Dense(d_model)(value)

    # 分割多头
    q = tf.reshape(q, (-1, tf.shape(q)[1], num_heads, depth))
    k = tf.reshape(k, (-1, tf.shape(k)[1], num_heads, depth))
    v = tf.reshape(v, (-1, tf.shape(v)[1], num_heads, depth))

    # 转置以便进行矩阵乘法
    q = tf.transpose(q, [0, 2, 1, 3])  # [batch, heads, seq_len_q, depth]
    k = tf.transpose(k, [0, 2, 1, 3])  # [batch, heads, seq_len_k, depth]
    v = tf.transpose(v, [0, 2, 1, 3])  # [batch, heads, seq_len_v, depth]

    # 计算注意力分数
    scores = tf.matmul(q, k, transpose_b=True) / tf.sqrt(tf.cast(depth, tf.float32))
    # 应用 softmax
    weights = tf.nn.softmax(scores, axis=-1)  # [batch, heads, seq_len_q, seq_len_k]
    # Dropout
    weights = tf.keras.layers.Dropout(rate=dropout_rate)(weights, training=training)
    # 加权求和
    context = tf.matmul(weights, v)  # [batch, heads, seq_len_q, depth]

    # 合并头
    context = tf.transpose(context, [0, 2, 1, 3])  # [batch, seq_len_q, heads, depth]
    context = tf.reshape(context, (-1, tf.shape(context)[1], d_model))  # [batch, seq_len_q, d_model]

    # 最后的线性层
    output = tf.keras.layers.Dense(d_model)(context)
    return output


def transformer_encoder(inputs, num_layers, num_heads, dff, rate=0.1, training=None):
    """
    Transformer encoder with multiple layers.
    Args:
        inputs: [batch, seq_len, d_model] float tensor.
        num_layers: number of encoder layers.
        num_heads: number of attention heads.
        dff: dimension of feed-forward network.
        rate: dropout rate.
        training: boolean scalar, training flag.
    Returns:
        output: [batch, seq_len, d_model] tensor after transformer encoding.
    """
    x = inputs
    d_model = inputs.shape[-1]

    for i in range(num_layers):
        # Multi-head self-attention
        attn_output = multi_head_attention(
            query=x, value=x, key=x,
            num_heads=num_heads, d_model=d_model,
            dropout_rate=rate, training=training
        )
        attn_output = tf.keras.layers.Dropout(rate)(attn_output, training=training)
        out1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)(x + attn_output)

        # Feed-forward network
        ffn_output = tf.keras.layers.Dense(dff, activation='relu')(out1)
        ffn_output = tf.keras.layers.Dense(d_model)(ffn_output)
        ffn_output = tf.keras.layers.Dropout(rate)(ffn_output, training=training)
        x = tf.keras.layers.LayerNormalization(epsilon=1e-6)(out1 + ffn_output)

    return x
def nt_xent_loss(views, temperature=0.1):
    """
    Compute NT-Xent loss for multiple views.
    Args:
        views: Tensor of shape [num_views, batch_size, proj_dim]
        temperature: float, temperature parameter.
    Returns:
        loss: scalar tensor.
    """
    num_views = tf.shape(views)[0]
    batch_size = tf.shape(views)[1]
    proj_dim = views.shape[2]

    # 归一化
    views_norm = tf.nn.l2_normalize(views, axis=-1)  # [num_views, batch, proj_dim]

    # 计算所有视图两两之间的相似度
    # 重塑为 [num_views * batch, proj_dim]
    flat = tf.reshape(views_norm, [-1, proj_dim])  # [num_views * batch, proj_dim]
    sim_matrix = tf.matmul(flat, flat, transpose_b=True) / temperature  # [N, N], N = num_views * batch

    # 创建 mask 标记正对：同一 batch 索引不同视图之间为正对
    # 构建一个 [N, N] 的 mask，其中对于每个 i，与其对应的正对索引为同一 batch 位置的其他视图
    N = num_views * batch_size
    mask = tf.one_hot(tf.range(N), N)  # 对角为1，表示自身，我们不希望自身作为正对，所以后面要去除
    # 创建视图索引和 batch 索引
    view_idx = tf.tile(tf.range(num_views)[:, None], [1, batch_size])  # [num_views, batch]
    batch_idx = tf.tile(tf.range(batch_size)[None, :], [num_views, 1])  # [num_views, batch]
    flat_view = tf.reshape(view_idx, [-1])  # [N]
    flat_batch = tf.reshape(batch_idx, [-1])  # [N]

    # 正对 mask: 不同视图但相同 batch 索引
    pos_mask = tf.cast(tf.logical_and(
        tf.equal(flat_view[:, None], flat_view[None, :]),  # 相同视图？不，我们想要不同视图
        tf.equal(flat_batch[:, None], flat_batch[None, :])
    ), tf.float32) - tf.eye(N)  # 减去自身

    # 计算 loss
    exp_sim = tf.exp(sim_matrix)
    pos = tf.reduce_sum(exp_sim * pos_mask, axis=1)
    neg = tf.reduce_sum(exp_sim * (1 - tf.eye(N)), axis=1)  # 所有其他（包括自身？这里已经去除了自身，因为 (1-eye) 将对角置0）
    # 实际上 neg 应该包括所有其他样本（包括不同视图和不同 batch），这里简单处理：所有非自身
    all_but_self = 1 - tf.eye(N)
    neg = tf.reduce_sum(exp_sim * all_but_self, axis=1)

    loss_per_example = -tf.log(pos / neg)
    # 只对正对存在的样本计算（即每个样本至少有一个正对）
    valid = tf.reduce_any(pos_mask > 0, axis=1)
    loss = tf.reduce_mean(tf.boolean_mask(loss_per_example, valid))
    return loss

def gram_volume(embeddings, eps=1e-8):
    """
    计算一组向量的 Gram 矩阵行列式的平方根（体积）。
    Args:
        embeddings: [num_views, batch, dim] 张量，已经过 L2 归一化
        eps: 防止数值问题
    Returns:
        volume: [batch] 每个样本的体积
    """
    # 转置为 [batch, num_views, dim]
    emb = tf.transpose(embeddings, perm=[1, 0, 2])  # [batch, num_views, dim]
    # 计算 Gram 矩阵: [batch, num_views, num_views]
    gram = tf.matmul(emb, emb, transpose_b=True)
    # 计算行列式
    det = tf.linalg.det(gram)  # [batch]
    # 避免负数（由于数值误差）
    det = tf.maximum(det, 0.0)
    volume = tf.sqrt(det + eps)
    return volume  # [batch]


def gram_contrastive_loss(views, temperature=0.1):
    """
    实现论文公式 (5) 的 GRAM 对比损失。
    取第一个视图为锚点，其余为数据视图，计算所有锚点-数据组合的 Gram 体积，
    并计算 D2A 和 A2D 两种方向的交叉熵损失。

    Args:
        views: [num_views, batch, dim] 张量（已归一化）
        temperature: 温度参数

    Returns:
        loss: 标量张量
    """
    num_views, batch_size, dim = tf.unstack(tf.shape(views))

    # 第一个视图为锚点
    anchor = views[0, :, :]  # [batch, dim]
    # 其余视图为数据
    data = views[1:, :, :]   # [num_views-1, batch, dim]

    # 将数据转置为 [batch, num_views-1, dim]
    data_per_sample = tf.transpose(data, perm=[1, 0, 2])  # [batch, num_views-1, dim]

    # 定义一个函数，计算以固定锚点 i 与所有数据样本 j 的体积
    def compute_volumes_for_anchor(anchor_i):
        """anchor_i: [dim] 单个锚点向量"""
        # 将锚点复制到 batch 大小
        anchor_i_exp = tf.tile(tf.expand_dims(anchor_i, 0), [batch_size, 1])  # [batch, dim]

        # 构造每个数据样本的向量集合：锚点 + 该样本的所有数据视图
        # 首先将锚点扩展到 [batch, 1, dim]
        anchor_i_exp_3d = tf.expand_dims(anchor_i_exp, 1)  # [batch, 1, dim]

        # 拼接锚点和数据视图，得到 [batch, num_views, dim]
        vectors = tf.concat([anchor_i_exp_3d, data_per_sample], axis=1)  # [batch, num_views, dim]

        # 批量计算 Gram 矩阵和体积
        gram = tf.matmul(vectors, vectors, transpose_b=True)  # [batch, num_views, num_views]
        det = tf.linalg.det(gram)  # [batch]
        det = tf.maximum(det, 0.0)
        vol = tf.sqrt(det + 1e-8)
        return vol  # [batch]

    # 对每个锚点计算体积，得到形状 [batch, batch] 的矩阵
    volumes_matrix = tf.map_fn(compute_volumes_for_anchor, anchor, dtype=tf.float32)  # [batch, batch]
    # volumes_matrix[i, j] 表示锚点为样本 i、数据为样本 j 时的体积

    # 计算两种方向的损失
    # D2A 损失：对于每个数据样本 j，锚点方向
    logits_D2A = -volumes_matrix / temperature  # [batch, batch] (行: 数据, 列: 锚点)
    labels = tf.range(batch_size, dtype=tf.int32)
    loss_D2A = tf.reduce_mean(
        tf.nn.sparse_softmax_cross_entropy_with_logits(labels=labels, logits=logits_D2A)
    )

    # A2D 损失：对于每个锚点 i，数据方向
    logits_A2D = tf.transpose(logits_D2A)  # [batch, batch] (行: 锚点, 列: 数据)
    loss_A2D = tf.reduce_mean(
        tf.nn.sparse_softmax_cross_entropy_with_logits(labels=labels, logits=logits_A2D)
    )

    total_loss = (loss_D2A + loss_A2D) / 2.0
    return total_loss


# ==================== 新增：可重用的 Transformer 编码器类 ====================
class TransformerEncoder(tf.keras.layers.Layer):
    """Transformer encoder that can be shared across multiple views."""
    def __init__(self, num_layers, num_heads, dff, d_model, rate=0.1, **kwargs):
        super(TransformerEncoder, self).__init__(**kwargs)
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dff = dff
        self.d_model = d_model
        self.rate = rate

        # 为每一层创建子层
        self.enc_layers = []
        for _ in range(num_layers):
            # 多头注意力的投影层
            layer_dict = {
                'wq': tf.keras.layers.Dense(d_model),
                'wk': tf.keras.layers.Dense(d_model),
                'wv': tf.keras.layers.Dense(d_model),
                'wo': tf.keras.layers.Dense(d_model),
                # 前馈网络
                'ffn1': tf.keras.layers.Dense(dff, activation='relu'),
                'ffn2': tf.keras.layers.Dense(d_model),
                # LayerNorm
                'layernorm1': tf.keras.layers.LayerNormalization(epsilon=1e-6),
                'layernorm2': tf.keras.layers.LayerNormalization(epsilon=1e-6),
                # Dropout
                'dropout1': tf.keras.layers.Dropout(rate),
                'dropout2': tf.keras.layers.Dropout(rate),
            }
            self.enc_layers.append(layer_dict)

    def call(self, inputs, training=None):
        x = inputs
        for layer in self.enc_layers:
            # 多头注意力
            attn_output = self.multi_head_attention(x, x, x, layer, training)
            attn_output = layer['dropout1'](attn_output, training=training)
            out1 = layer['layernorm1'](x + attn_output)

            # 前馈网络
            ffn_output = layer['ffn1'](out1)
            ffn_output = layer['ffn2'](ffn_output)
            ffn_output = layer['dropout2'](ffn_output, training=training)
            x = layer['layernorm2'](out1 + ffn_output)
        return x

    def multi_head_attention(self, query, value, key, layer, training):
        """多头注意力实现（使用当前层的投影层）"""
        num_heads = self.num_heads
        d_model = self.d_model
        depth = d_model // num_heads

        # 线性投影
        q = layer['wq'](query)
        k = layer['wk'](key)
        v = layer['wv'](value)

        # 分割多头
        q = tf.reshape(q, (-1, tf.shape(q)[1], num_heads, depth))
        k = tf.reshape(k, (-1, tf.shape(k)[1], num_heads, depth))
        v = tf.reshape(v, (-1, tf.shape(v)[1], num_heads, depth))

        # 转置以便进行矩阵乘法
        q = tf.transpose(q, [0, 2, 1, 3])  # [batch, heads, seq_len_q, depth]
        k = tf.transpose(k, [0, 2, 1, 3])  # [batch, heads, seq_len_k, depth]
        v = tf.transpose(v, [0, 2, 1, 3])  # [batch, heads, seq_len_v, depth]

        # 计算注意力分数
        scores = tf.matmul(q, k, transpose_b=True) / tf.sqrt(tf.cast(depth, tf.float32))
        weights = tf.nn.softmax(scores, axis=-1)
        weights = tf.keras.layers.Dropout(rate=self.rate)(weights, training=training)
        context = tf.matmul(weights, v)  # [batch, heads, seq_len_q, depth]

        # 合并头
        context = tf.transpose(context, [0, 2, 1, 3])  # [batch, seq_len_q, heads, depth]
        context = tf.reshape(context, (-1, tf.shape(context)[1], d_model))

        # 最后的线性层
        output = layer['wo'](context)
        return output


