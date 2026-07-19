# from typing import Union, List, Callable
# import tensorflow as tf
# import layers
# import rnn_cell
# CELL_TYPES = ['LRAN', 'RAN', 'LSTM', 'GRU']
# class CANTRIPModel(object):

#     def __init__(self,
#                  max_seq_len: int,
#                  max_snapshot_size: int,
#                  vocabulary_size: int,
#                  observation_embedding_size: int,
#                  delta_encoding_size: int,
#                  num_hidden: Union[int, List[int]],
#                  cell_type: str,
#                  batch_size: int,
#                  snapshot_encoder: Callable[['CANTRIPModel'], tf.Tensor],
#                  dropout: float = 0.,
#                  vocab_dropout: float = None,
#                  num_classes: int = 2,
#                  delta_combine: str = "concat",
#                  embed_delta: bool = False,
#                  rnn_highway_depth: int = 3,
#                  rnn_direction='forward'):
     
#         self.max_seq_len = max_seq_len
#         self.max_snapshot_size = max_snapshot_size
#         self.vocabulary_size = vocabulary_size
#         self.embedding_size = observation_embedding_size
#         self.num_hidden = num_hidden
#         self.batch_size = batch_size
#         self.num_classes = num_classes
#         self.delta_encoding_size = delta_encoding_size
#         self.dropout = dropout
#         self.vocab_dropout = vocab_dropout or dropout
#         self.cell_type = cell_type
#         self.delta_combine = delta_combine
#         self.embed_delta = embed_delta
#         self.rnn_highway_depth = rnn_highway_depth
#         self.rnn_direction = rnn_direction

#         if delta_combine == 'add' and not self.embed_delta and self.embedding_size != self.delta_encoding_size:
#             print("Cannot add delta embeddings of size %d to observation encodings of size %d, "
#                   "setting embed_delta=True" %
#                   (self.delta_encoding_size, self.embedding_size))
#             self.embed_delta = True

#         # Build computation graph
#         # self.regularizer = tfcontrib.layers.l1_regularizer(0.05)
#         with tf.variable_scope('cantrip'):
#             self._add_placeholders()
#             with tf.variable_scope('snapshot_encoder'):  # , regularizer=self.regularizer):
#                 self.snapshot_encodings = snapshot_encoder(self)

#             if self.embed_delta:
#                 with tf.variable_scope('delta_encoder'):
#                     self.delta_inputs = tf.keras.layers.Dense(units=self.embedding_size,
#                                                               activation=None,
#                                                               name='delta_embeddings')(self.deltas)
#             else:
#                 self.delta_inputs = self.deltas

#             self._add_seq_rnn(cell_type)
#             # Convert to sexy logits
#             self.logits = tf.keras.layers.Dense(units=self.num_classes,
#                                                 activation=None,
#                                                 name='class_logits')(self.seq_final_output)
#         self._add_postprocessing()

#     def _add_placeholders(self):
#         """Add TensorFlow placeholders/feeds which are used as inputs to the model for each mini-batch"""
#         # Observation IDs
#         self.observations = tf.placeholder(tf.int32, [self.batch_size, self.max_seq_len, self.max_snapshot_size],
#                                            name="observations")

#         # Elapsed time deltas
#         self.deltas = tf.placeholder(tf.float32, [self.batch_size, self.max_seq_len, self.delta_encoding_size],
#                                      name="deltas")

#         # Snapshot sizes
#         self.snapshot_sizes = tf.placeholder(tf.int32, [self.batch_size, self.max_seq_len], name="snapshot_sizes")

#         # Chronology lengths
#         self.seq_lengths = tf.placeholder(tf.int32, [self.batch_size], name="seq_lengths")

#         # Label
#         self.labels = tf.placeholder(tf.int32, [self.batch_size], name="labels")

#         # Training
#         self.training = tf.placeholder(tf.bool, name="training")

#     def _add_seq_rnn(self, cell_type: str):
#         """Add the clinical picture inference module; implemented in as an RNN. """
#         with tf.variable_scope('sequence'):
#             # Add dropout on deltas
#             if self.dropout > 0:
#                 self.delta_inputs = tf.keras.layers.Dropout(rate=self.dropout)(self.delta_inputs,
#                                                                                training=self.training)

#             # Concat observation_t and delta_t (deltas are already shifted by one)
#             if self.delta_combine == 'concat':
#                 self.x = tf.concat([self.snapshot_encodings, self.delta_inputs], axis=-1, name='rnn_input_concat')
#             elif self.delta_combine == 'add':
#                 self.x = self.snapshot_encodings + self.delta_inputs
#             else:
#                 raise ValueError("Invalid delta combination method: %s" % self.delta_combine)

#             # Add dropout on concatenated inputs
#             if self.dropout > 0:
#                 self.x = tf.keras.layers.Dropout(rate=self.dropout)(self.x, training=self.training)

#             _cell_types = {
#                 # Original RAN from https://arxiv.org/abs/1705.07393
#                 'RAN': rnn_cell.RANCell,
#                 'RAN-LN': lambda units: rnn_cell.RANCell(units, normalize=True),
#                 'VHRAN': lambda units: rnn_cell.VHRANCell(units, self.x.shape[-1], depth=self.rnn_highway_depth),
#                 'VHRAN-LN': lambda units: rnn_cell.VHRANCell(units, self.x.shape[-1], depth=self.rnn_highway_depth,
#                                                              normalize=True),
#                 'RHN': lambda units: rnn_cell.RHNCell(units, self.x.shape[-1],
#                                                       depth=self.rnn_highway_depth,
#                                                       is_training=self.training),
#                 'RHN-LN': lambda units: rnn_cell.RHNCell(units, self.x.shape[-1],
#                                                          depth=self.rnn_highway_depth,
#                                                          is_training=self.training,
#                                                          normalize=True),
#                 # Super secret simplified RAN variant from Eq. group (2) in https://arxiv.org/abs/1705.07393
#                 # 'LRAN': lambda num_cells: rnn_cell.SimpleRANCell(self.x.shape[-1]),
#                 # 'LRAN-LN': lambda num_cells: rnn_cell.SimpleRANCell(self.x.shape[-1], normalize=True),
#                 'LSTM': tf.nn.rnn_cell.BasicLSTMCell,
#                 'LSTM-LN': tf.contrib.rnn.LayerNormBasicLSTMCell,
#                 'GRU': tf.nn.rnn_cell.GRUCell,
#                 'GRU-LN': rnn_cell.LayerNormGRUCell
#             }

#             if cell_type not in _cell_types:
#                 raise ValueError('unsupported cell type %s', cell_type)

#             self.cell_fn = _cell_types[cell_type]

#             if self.rnn_direction == 'bidirectional':
#                 self.seq_final_output = layers.bidirectional_rnn_layer(self.cell_fn,
#                                                                        self.num_hidden, self.x, self.seq_lengths)
#             else:
#                 self.seq_final_output = layers.rnn_layer(self.cell_fn, self.num_hidden, self.x, self.seq_lengths)

#             print('Final output:', self.seq_final_output)

#             # Even more fun dropout
#             if self.dropout > 0:
#                 self.seq_final_output = \
#                     tf.keras.layers.Dropout(rate=self.dropout)(self.seq_final_output, training=self.training)

#     def _add_postprocessing(self):
#         """Categorical arg-max prediction for disease-risk"""
#         # Class labels (used mainly for metrics)
#         self.y = tf.argmax(self.logits, axis=-1, output_type=tf.int32, name='class_predictions')

# from typing import Union, List, Callable
# import tensorflow as tf
# import layers
# import rnn_cell

# CELL_TYPES = ['LRAN', 'RAN', 'LSTM', 'GRU']

# class CANTRIPModel(object):

#     def __init__(self,
#                  max_seq_len: int,
#                  max_snapshot_size: int,
#                  vocabulary_size: int,
#                  observation_embedding_size: int,
#                  delta_encoding_size: int,
#                  num_hidden: Union[int, List[int]],
#                  cell_type: str,
#                  batch_size: int,
#                  snapshot_encoder: Callable[['CANTRIPModel'], tf.Tensor],
#                  dropout: float = 0.,
#                  vocab_dropout: float = None,
#                  num_classes: int = 2,
#                  delta_combine: str = "concat",
#                  embed_delta: bool = False,
#                  rnn_highway_depth: int = 3,
#                  rnn_direction='forward',
#                  # 新增多尺度参数
#                  multiscale_windows: List[int] = None,
#                  multiscale_projection: bool = False,
#                  # 新增 Transformer 参数
#                  use_transformer: bool = False,
#                  transformer_num_layers: int = 2,
#                  transformer_num_heads: int = 4,
#                  transformer_dff: int = 512):
#         """
#         :param multiscale_windows: list of window sizes for multi-scale aggregation, e.g., [1,3,7].
#         :param multiscale_projection: if True, project concatenated multi-scale features back to embedding_size.
#         :param use_transformer: if True, replace RNN with Transformer.
#         :param transformer_num_layers: number of Transformer encoder layers.
#         :param transformer_num_heads: number of attention heads.
#         :param transformer_dff: dimension of feed-forward network.
#         """
#         self.max_seq_len = max_seq_len
#         self.max_snapshot_size = max_snapshot_size
#         self.vocabulary_size = vocabulary_size
#         self.embedding_size = observation_embedding_size
#         self.num_hidden = num_hidden
#         self.batch_size = batch_size
#         self.num_classes = num_classes
#         self.delta_encoding_size = delta_encoding_size
#         self.dropout = dropout
#         self.vocab_dropout = vocab_dropout or dropout
#         self.cell_type = cell_type
#         self.delta_combine = delta_combine
#         self.embed_delta = embed_delta
#         self.rnn_highway_depth = rnn_highway_depth
#         self.rnn_direction = rnn_direction

#         # 多尺度参数
#         self.multiscale_windows = multiscale_windows if multiscale_windows else []
#         self.multiscale_projection = multiscale_projection

#         # Transformer 参数
#         self.use_transformer = use_transformer
#         self.transformer_num_layers = transformer_num_layers
#         self.transformer_num_heads = transformer_num_heads
#         self.transformer_dff = transformer_dff

#         # 如果启用多尺度且 delta_combine 为 add，自动改为 concat
#         if self.multiscale_windows and self.delta_combine == 'add':
#             print("Multi-scale enabled: changing delta_combine from 'add' to 'concat'")
#             self.delta_combine = 'concat'

#         if delta_combine == 'add' and not self.embed_delta and self.embedding_size != self.delta_encoding_size:
#             print("Cannot add delta embeddings of size %d to observation encodings of size %d, "
#                   "setting embed_delta=True" %
#                   (self.delta_encoding_size, self.embedding_size))
#             self.embed_delta = True

#         # Build computation graph
#         with tf.variable_scope('cantrip'):
#             self._add_placeholders()
#             with tf.variable_scope('snapshot_encoder'):
#                 self.snapshot_encodings = snapshot_encoder(self)

#             # 多尺度聚合
#             if self.multiscale_windows:
#                 with tf.variable_scope('multiscale_aggregation'):
#                     multiscale_outputs = []
#                     for w in self.multiscale_windows:
#                         # 平均池化，padding='SAME' 自动处理长度不足的情况
#                         pooled = tf.nn.avg_pool1d(self.snapshot_encodings,
#                                                   ksize=w,
#                                                   strides=1,
#                                                   padding='SAME')
#                         multiscale_outputs.append(pooled)
#                     concat_enc = tf.concat(multiscale_outputs, axis=-1)
#                     # 可选投影回原嵌入维度
#                     if self.multiscale_projection:
#                         self.snapshot_encodings = tf.keras.layers.Dense(
#                             units=self.embedding_size,
#                             activation=None,
#                             name='multiscale_projection'
#                         )(concat_enc)
#                     else:
#                         self.snapshot_encodings = concat_enc

#             if self.embed_delta:
#                 with tf.variable_scope('delta_encoder'):
#                     self.delta_inputs = tf.keras.layers.Dense(units=self.embedding_size,
#                                                               activation=None,
#                                                               name='delta_embeddings')(self.deltas)
#             else:
#                 self.delta_inputs = self.deltas

#             self._add_seq_encoder()  # 统一时序编码入口
#             self.logits = tf.keras.layers.Dense(units=self.num_classes,
#                                                 activation=None,
#                                                 name='class_logits')(self.seq_final_output)
#         self._add_postprocessing()

#     def _add_placeholders(self):
#         """Add TensorFlow placeholders/feeds which are used as inputs to the model for each mini-batch"""
#         self.observations = tf.placeholder(tf.int32, [self.batch_size, self.max_seq_len, self.max_snapshot_size],
#                                            name="observations")
#         self.deltas = tf.placeholder(tf.float32, [self.batch_size, self.max_seq_len, self.delta_encoding_size],
#                                      name="deltas")
#         self.snapshot_sizes = tf.placeholder(tf.int32, [self.batch_size, self.max_seq_len], name="snapshot_sizes")
#         self.seq_lengths = tf.placeholder(tf.int32, [self.batch_size], name="seq_lengths")
#         self.labels = tf.placeholder(tf.int32, [self.batch_size], name="labels")
#         self.training = tf.placeholder(tf.bool, name="training")

#     def _add_seq_encoder(self):
#         """Unified sequence encoder (RNN or Transformer)."""
#         with tf.variable_scope('sequence'):
#             # Dropout on deltas
#             if self.dropout > 0:
#                 self.delta_inputs = tf.keras.layers.Dropout(rate=self.dropout)(self.delta_inputs,
#                                                                                training=self.training)

#             # Combine snapshot and delta
#             if self.delta_combine == 'concat':
#                 self.x = tf.concat([self.snapshot_encodings, self.delta_inputs], axis=-1, name='rnn_input_concat')
#             elif self.delta_combine == 'add':
#                 self.x = self.snapshot_encodings + self.delta_inputs
#             else:
#                 raise ValueError("Invalid delta combination method: %s" % self.delta_combine)

#             if self.dropout > 0:
#                 self.x = tf.keras.layers.Dropout(rate=self.dropout)(self.x, training=self.training)

#             if self.use_transformer:
#                 self._add_transformer()
#             else:
#                 self._add_rnn()

#     def _add_rnn(self):
#         """Original RNN-based sequence encoder."""
#         _cell_types = {
#             'RAN': rnn_cell.RANCell,
#             'RAN-LN': lambda units: rnn_cell.RANCell(units, normalize=True),
#             'VHRAN': lambda units: rnn_cell.VHRANCell(units, self.x.shape[-1], depth=self.rnn_highway_depth),
#             'VHRAN-LN': lambda units: rnn_cell.VHRANCell(units, self.x.shape[-1], depth=self.rnn_highway_depth,
#                                                          normalize=True),
#             'RHN': lambda units: rnn_cell.RHNCell(units, self.x.shape[-1],
#                                                   depth=self.rnn_highway_depth,
#                                                   is_training=self.training),
#             'RHN-LN': lambda units: rnn_cell.RHNCell(units, self.x.shape[-1],
#                                                      depth=self.rnn_highway_depth,
#                                                      is_training=self.training,
#                                                      normalize=True),
#             'LSTM': tf.nn.rnn_cell.BasicLSTMCell,
#             'LSTM-LN': tf.contrib.rnn.LayerNormBasicLSTMCell,
#             'GRU': tf.nn.rnn_cell.GRUCell,
#             'GRU-LN': rnn_cell.LayerNormGRUCell
#         }
#         if self.cell_type not in _cell_types:
#             raise ValueError('unsupported cell type %s', self.cell_type)

#         self.cell_fn = _cell_types[self.cell_type]

#         if self.rnn_direction == 'bidirectional':
#             self.seq_final_output = layers.bidirectional_rnn_layer(self.cell_fn,
#                                                                    self.num_hidden, self.x, self.seq_lengths)
#         else:
#             self.seq_final_output = layers.rnn_layer(self.cell_fn, self.num_hidden, self.x, self.seq_lengths)

#         print('RNN final output:', self.seq_final_output)

#         if self.dropout > 0:
#             self.seq_final_output = tf.keras.layers.Dropout(rate=self.dropout)(self.seq_final_output,
#                                                                                training=self.training)

#     def _add_transformer(self):
#         """Transformer-based sequence encoder."""
#         d_model = self.x.shape[-1]

#         # Create mask for padding based on seq_lengths (for average pooling later)
#         mask = tf.sequence_mask(self.seq_lengths, maxlen=tf.shape(self.x)[1], dtype=tf.float32)
#         mask = tf.expand_dims(mask, axis=-1)  # [batch, seq_len, 1]

#         # Apply Transformer layers
#         transformer_output = layers.transformer_encoder(
#             inputs=self.x,
#             num_layers=self.transformer_num_layers,
#             num_heads=self.transformer_num_heads,
#             dff=self.transformer_dff,
#             rate=self.dropout,
#             training=self.training
#         )  # shape: [batch, seq_len, d_model]

#         # Masked average pooling: sum over valid positions / sequence length
#         masked_sum = tf.reduce_sum(transformer_output * mask, axis=1)  # [batch, d_model]
#         seq_lengths_float = tf.cast(tf.expand_dims(self.seq_lengths, axis=-1), tf.float32)
#         self.seq_final_output = masked_sum / tf.maximum(seq_lengths_float, 1.0)

#         print('Transformer output (pooled):', self.seq_final_output)

#         if self.dropout > 0:
#             self.seq_final_output = tf.keras.layers.Dropout(rate=self.dropout)(self.seq_final_output,
#                                                                                training=self.training)

#     def _add_postprocessing(self):
#         """Categorical arg-max prediction for disease-risk"""
#         self.y = tf.argmax(self.logits, axis=-1, output_type=tf.int32, name='class_predictions')

# #多尺度+对比学习
# from typing import Union, List, Callable, Optional
# import tensorflow as tf
# import layers
# import rnn_cell
# from layers import TransformerEncoder  # 新增导入

# CELL_TYPES = ['LRAN', 'RAN', 'LSTM', 'GRU']

# class CANTRIPModel(object):

#     def __init__(self,
#                  max_seq_len: int,
#                  max_snapshot_size: int,
#                  vocabulary_size: int,
#                  observation_embedding_size: int,
#                  delta_encoding_size: int,
#                  num_hidden: Union[int, List[int]],
#                  cell_type: str,
#                  batch_size: int,
#                  snapshot_encoder: Callable[['CANTRIPModel'], tf.Tensor],
#                  dropout: float = 0.,
#                  vocab_dropout: float = None,
#                  num_classes: int = 2,
#                  delta_combine: str = "concat",
#                  embed_delta: bool = False,
#                  rnn_highway_depth: int = 3,
#                  rnn_direction='forward',
#                  # 多尺度参数
#                  multiscale_windows: List[int] = None,
#                  multiscale_projection: bool = False,
#                  # 对比学习参数
#                  use_contrastive: bool = False,
#                  contrastive_weight: float = 0.1,
#                  contrastive_temperature: float = 0.1,
#                  contrastive_proj_dim: int = 128,
#                  # Transformer 参数
#                  use_transformer: bool = False,
#                  transformer_num_layers: int = 2,
#                  transformer_num_heads: int = 4,
#                  transformer_dff: int = 512,
#                  # 新增参数
#                  use_gram_loss: bool = False):
#         """
#         :param multiscale_windows: list of window sizes for multi-scale aggregation.
#         :param use_contrastive: if True, enable contrastive learning among multi-scale views.
#         :param contrastive_weight: weight of contrastive loss.
#         :param contrastive_temperature: temperature in NT-Xent loss.
#         :param contrastive_proj_dim: output dimension of projection head.
#         """
#         self.max_seq_len = max_seq_len
#         self.max_snapshot_size = max_snapshot_size
#         self.vocabulary_size = vocabulary_size
#         self.embedding_size = observation_embedding_size
#         self.num_hidden = num_hidden
#         self.batch_size = batch_size
#         self.num_classes = num_classes
#         self.delta_encoding_size = delta_encoding_size
#         self.dropout = dropout
#         self.vocab_dropout = vocab_dropout or dropout
#         self.cell_type = cell_type
#         self.delta_combine = delta_combine
#         self.embed_delta = embed_delta
#         self.rnn_highway_depth = rnn_highway_depth
#         self.rnn_direction = rnn_direction
#         self.use_gram_loss = use_gram_loss
#         # 多尺度参数
#         self.multiscale_windows = multiscale_windows if multiscale_windows else []
#         self.multiscale_projection = multiscale_projection

#         # 对比学习参数
#         self.use_contrastive = use_contrastive
#         self.contrastive_weight = contrastive_weight
#         self.contrastive_temperature = contrastive_temperature
#         self.contrastive_proj_dim = contrastive_proj_dim

#         # Transformer 参数
#         self.use_transformer = use_transformer
#         self.transformer_num_layers = transformer_num_layers
#         self.transformer_num_heads = transformer_num_heads
#         self.transformer_dff = transformer_dff

#         # 如果启用多尺度且 delta_combine 为 add，自动改为 concat
#         if self.multiscale_windows and self.delta_combine == 'add':
#             print("Multi-scale enabled: changing delta_combine from 'add' to 'concat'")
#             self.delta_combine = 'concat'

#         if delta_combine == 'add' and not self.embed_delta and self.embedding_size != self.delta_encoding_size:
#             print("Cannot add delta embeddings of size %d to observation encodings of size %d, "
#                   "setting embed_delta=True" %
#                   (self.delta_encoding_size, self.embedding_size))
#             self.embed_delta = True

#         # Build computation graph
#         with tf.variable_scope('cantrip'):
#             self._add_placeholders()
#             with tf.variable_scope('snapshot_encoder'):
#                 self.snapshot_encodings = snapshot_encoder(self)

#             # 多尺度聚合：保留每个尺度的输出（如果启用对比学习）
#             if self.multiscale_windows:
#                 with tf.variable_scope('multiscale_aggregation'):
#                     multiscale_outputs = []
#                     for w in self.multiscale_windows:
#                         pooled = tf.nn.avg_pool1d(self.snapshot_encodings,
#                                                   ksize=w,
#                                                   strides=1,
#                                                   padding='SAME')
#                         multiscale_outputs.append(pooled)

#                     if self.use_contrastive:
#                         # 保留每个尺度的张量，用于后续分别处理
#                         self.multiscale_outputs = multiscale_outputs  # list of [batch, seq_len, embedding_size]
#                         # 如果需要投影，可以在此处对每个尺度单独投影，但为了简化，暂不投影
#                     else:
#                         # 原有行为：concat 后可选投影
#                         concat_enc = tf.concat(multiscale_outputs, axis=-1)
#                         if self.multiscale_projection:
#                             self.snapshot_encodings = tf.keras.layers.Dense(
#                                 units=self.embedding_size,
#                                 activation=None,
#                                 name='multiscale_projection'
#                             )(concat_enc)
#                         else:
#                             self.snapshot_encodings = concat_enc
#             else:
#                 # 没有多尺度时，设置一个列表便于统一处理
#                 self.multiscale_outputs = [self.snapshot_encodings]

#             # Delta 编码
#             if self.embed_delta:
#                 with tf.variable_scope('delta_encoder'):
#                     self.delta_inputs = tf.keras.layers.Dense(units=self.embedding_size,
#                                                               activation=None,
#                                                               name='delta_embeddings')(self.deltas)
#             else:
#                 self.delta_inputs = self.deltas

#             # 时序编码（RNN 或 Transformer）
#             self._add_seq_encoder()

#             # 分类 logits 使用第一个视图的输出（或者平均）
#             # 注意：如果使用对比学习，self.seq_final_output 是一个列表
#             if self.use_contrastive:
#                 # 可以使用第一个视图或所有视图的平均进行分类
#                 main_output = self.seq_final_output[0]  # 简单使用第一个视图
#             else:
#                 main_output = self.seq_final_output

#             self.logits = tf.keras.layers.Dense(units=self.num_classes,
#                                                 activation=None,
#                                                 name='class_logits')(main_output)

#             # 如果启用对比学习，添加对比损失
#             if self.use_contrastive:
#                 self._add_contrastive_loss()

#         self._add_postprocessing()

#     def _add_placeholders(self):
#         """Add TensorFlow placeholders/feeds which are used as inputs to the model for each mini-batch"""
#         self.observations = tf.placeholder(tf.int32, [self.batch_size, self.max_seq_len, self.max_snapshot_size],
#                                            name="observations")
#         self.deltas = tf.placeholder(tf.float32, [self.batch_size, self.max_seq_len, self.delta_encoding_size],
#                                      name="deltas")
#         self.snapshot_sizes = tf.placeholder(tf.int32, [self.batch_size, self.max_seq_len], name="snapshot_sizes")
#         self.seq_lengths = tf.placeholder(tf.int32, [self.batch_size], name="seq_lengths")
#         self.labels = tf.placeholder(tf.int32, [self.batch_size], name="labels")
#         self.training = tf.placeholder(tf.bool, name="training")
    
# #     def _add_seq_encoder(self):
# #         with tf.variable_scope('sequence'):
# #             if self.dropout > 0:
# #                 self.delta_inputs = tf.keras.layers.Dropout(rate=self.dropout)(self.delta_inputs,
# #                                                                            training=self.training)
# #             if self.use_contrastive:
# #                 views_inputs = []
# #                 for i, view in enumerate(self.multiscale_outputs):
# #                     if self.delta_combine == 'concat':
# #                         x_i = tf.concat([view, self.delta_inputs], axis=-1, name='view{}_input_concat'.format(i))
# #                     elif self.delta_combine == 'add':
# #                         x_i = view + self.delta_inputs
# #                     else:
# #                         raise ValueError("Invalid delta combination method: %s" % self.delta_combine)
# #                     if self.dropout > 0:
# #                         x_i = tf.keras.layers.Dropout(rate=self.dropout)(x_i, training=self.training)
# #                     views_inputs.append(x_i)

# #                 self.seq_final_output = []  # 存放每个视图的最终表示
# #                 if self.use_transformer:
# #                     d_model = views_inputs[0].shape[-1]  # 所有视图输入维度相同
# #                     transformer_enc = TransformerEncoder(
# #                         num_layers=self.transformer_num_layers,
# #                         num_heads=self.transformer_num_heads,
# #                         dff=self.transformer_dff,
# #                         d_model=d_model,
# #                         rate=self.dropout
# #                     )
# #                     for x_i in views_inputs:
# #                         encoded = transformer_enc(x_i, training=self.training)
# #                         mask = tf.sequence_mask(self.seq_lengths, maxlen=tf.shape(x_i)[1], dtype=tf.float32)
# #                         mask = tf.expand_dims(mask, axis=-1)
# #                         masked_sum = tf.reduce_sum(encoded * mask, axis=1)
# #                         seq_len_float = tf.cast(tf.expand_dims(self.seq_lengths, axis=-1), tf.float32)
# #                         pooled = masked_sum / tf.maximum(seq_len_float, 1.0)
# #                         self.seq_final_output.append(pooled)

# #                     print('Transformer final outputs (multiple views):', [out.shape for out in self.seq_final_output])

# #                     if self.dropout > 0:
# #                         for i in range(len(self.seq_final_output)):
# #                             self.seq_final_output[i] = tf.keras.layers.Dropout(rate=self.dropout)(
# #                             self.seq_final_output[i], training=self.training)

# #                     else:
# #                 # ----- 多视图 RNN 编码（共享权重）-----
# #                         _cell_types = self._get_rnn_cell_types()
# #                         if self.cell_type not in _cell_types:
# #                             raise ValueError('unsupported cell type %s', self.cell_type)
# #                         cell_fn = _cell_types[self.cell_type]

# #                 # 为所有视图创建共享的 RNN 层
# #                         with tf.variable_scope("shared_rnn") as scope:
# #                             for i, x_i in enumerate(views_inputs):
# #                                 if i > 0:
# #                                     scope.reuse_variables()
# #                                 if self.rnn_direction == 'bidirectional':
# #                                     out_i = layers.bidirectional_rnn_layer(cell_fn,
# #                                                                    self.num_hidden, x_i, self.seq_lengths)
# #                                 else:
# #                                     out_i = layers.rnn_layer(cell_fn, self.num_hidden, x_i, self.seq_lengths)
# #                                 self.seq_final_output.append(out_i)

# #                         print('RNN final outputs (multiple views):', [out.shape for out in self.seq_final_output])

# #                         if self.dropout > 0:
# #                             for i in range(len(self.seq_final_output)):
# #                                 self.seq_final_output[i] = tf.keras.layers.Dropout(rate=self.dropout)(
# #                                     self.seq_final_output[i], training=self.training)

# #             else:
# #             # 单视图原有逻辑
# #                 if self.delta_combine == 'concat':
# #                     self.x = tf.concat([self.snapshot_encodings, self.delta_inputs], axis=-1, name='rnn_input_concat')
# #                 elif self.delta_combine == 'add':
# #                     self.x = self.snapshot_encodings + self.delta_inputs
# #                 else:
# #                     raise ValueError("Invalid delta combination method: %s" % self.delta_combine)

# #                 if self.dropout > 0:
# #                     self.x = tf.keras.layers.Dropout(rate=self.dropout)(self.x, training=self.training)

# #                 if self.use_transformer:
# #                     self._add_transformer()
# #                 else:
# #                     self._add_rnn()
    
    

#     def _add_seq_encoder(self):
#         """Unified sequence encoder (RNN or Transformer) supporting multiple views."""
#         with tf.variable_scope('sequence'):
#             # Dropout on deltas
#             if self.dropout > 0:
#                 self.delta_inputs = tf.keras.layers.Dropout(rate=self.dropout)(self.delta_inputs,
#                                                                                training=self.training)

#             if self.use_contrastive:
#                 # 对每个尺度分别处理
#                 views_inputs = []
#                 for i, view in enumerate(self.multiscale_outputs):
#                     # Combine snapshot and delta
#                     if self.delta_combine == 'concat':
#                         x_i = tf.concat([view, self.delta_inputs], axis=-1, name='view{}_input_concat'.format(i))
#                     elif self.delta_combine == 'add':
#                         x_i = view + self.delta_inputs
#                     else:
#                         raise ValueError("Invalid delta combination method: %s" % self.delta_combine)

#                     if self.dropout > 0:
#                         x_i = tf.keras.layers.Dropout(rate=self.dropout)(x_i, training=self.training)
#                     views_inputs.append(x_i)

#                 # 对每个视图运行时序编码（共享 RNN 权重）
#                 if self.use_transformer:
#                     raise NotImplementedError("Contrastive learning with Transformer not implemented in this version.")
#                 else:
#                     self.seq_final_output = []  # 存放每个视图的最终表示
#                     # 获取 RNN cell 函数
#                     _cell_types = self._get_rnn_cell_types()
#                     if self.cell_type not in _cell_types:
#                         raise ValueError('unsupported cell type %s', self.cell_type)
#                     cell_fn = _cell_types[self.cell_type]

#                     # 为所有视图创建共享的 RNN 层
#                     # 使用 variable_scope 并设置 reuse 来共享权重
#                     with tf.variable_scope("shared_rnn") as scope:
#                         for i, x_i in enumerate(views_inputs):
#                             if i > 0:
#                                 scope.reuse_variables()
#                             if self.rnn_direction == 'bidirectional':
#                                 out_i = layers.bidirectional_rnn_layer(cell_fn,
#                                                                        self.num_hidden, x_i, self.seq_lengths)
#                             else:
#                                 out_i = layers.rnn_layer(cell_fn, self.num_hidden, x_i, self.seq_lengths)
#                             self.seq_final_output.append(out_i)

#                     print('RNN final outputs (multiple views):', [out.shape for out in self.seq_final_output])

#                     if self.dropout > 0:
#                         for i in range(len(self.seq_final_output)):
#                             self.seq_final_output[i] = tf.keras.layers.Dropout(rate=self.dropout)(
#                                 self.seq_final_output[i], training=self.training)
#             else:
#                 # 单视图原有逻辑
#                 if self.delta_combine == 'concat':
#                     self.x = tf.concat([self.snapshot_encodings, self.delta_inputs], axis=-1, name='rnn_input_concat')
#                 elif self.delta_combine == 'add':
#                     self.x = self.snapshot_encodings + self.delta_inputs
#                 else:
#                     raise ValueError("Invalid delta combination method: %s" % self.delta_combine)

#                 if self.dropout > 0:
#                     self.x = tf.keras.layers.Dropout(rate=self.dropout)(self.x, training=self.training)

#                 if self.use_transformer:
#                     self._add_transformer()
#                 else:
#                     self._add_rnn()

#     def _get_rnn_cell_types(self):
#         return {
#             'RAN': rnn_cell.RANCell,
#             'RAN-LN': lambda units: rnn_cell.RANCell(units, normalize=True),
#             'VHRAN': lambda units: rnn_cell.VHRANCell(units, self.embedding_size, depth=self.rnn_highway_depth),
#             'VHRAN-LN': lambda units: rnn_cell.VHRANCell(units, self.embedding_size, depth=self.rnn_highway_depth,
#                                                          normalize=True),
#             'RHN': lambda units: rnn_cell.RHNCell(units, self.embedding_size,
#                                                   depth=self.rnn_highway_depth,
#                                                   is_training=self.training),
#             'RHN-LN': lambda units: rnn_cell.RHNCell(units, self.embedding_size,
#                                                      depth=self.rnn_highway_depth,
#                                                      is_training=self.training,
#                                                      normalize=True),
#             'LSTM': tf.nn.rnn_cell.BasicLSTMCell,
#             'LSTM-LN': tf.contrib.rnn.LayerNormBasicLSTMCell,
#             'GRU': tf.nn.rnn_cell.GRUCell,
#             'GRU-LN': rnn_cell.LayerNormGRUCell
#         }

#     def _add_rnn(self):
#         """Original RNN-based sequence encoder for single view."""
#         _cell_types = self._get_rnn_cell_types()
#         if self.cell_type not in _cell_types:
#             raise ValueError('unsupported cell type %s', self.cell_type)

#         self.cell_fn = _cell_types[self.cell_type]

#         if self.rnn_direction == 'bidirectional':
#             self.seq_final_output = layers.bidirectional_rnn_layer(self.cell_fn,
#                                                                    self.num_hidden, self.x, self.seq_lengths)
#         else:
#             self.seq_final_output = layers.rnn_layer(self.cell_fn, self.num_hidden, self.x, self.seq_lengths)

#         print('RNN final output:', self.seq_final_output)

#         if self.dropout > 0:
#             self.seq_final_output = tf.keras.layers.Dropout(rate=self.dropout)(self.seq_final_output,
#                                                                                training=self.training)

#     def _add_transformer(self):
#         """Transformer-based sequence encoder for single view."""
#         d_model = self.x.shape[-1]

#         mask = tf.sequence_mask(self.seq_lengths, maxlen=tf.shape(self.x)[1], dtype=tf.float32)
#         mask = tf.expand_dims(mask, axis=-1)

#         transformer_output = layers.transformer_encoder(
#             inputs=self.x,
#             num_layers=self.transformer_num_layers,
#             num_heads=self.transformer_num_heads,
#             dff=self.transformer_dff,
#             rate=self.dropout,
#             training=self.training
#         )

#         masked_sum = tf.reduce_sum(transformer_output * mask, axis=1)
#         seq_lengths_float = tf.cast(tf.expand_dims(self.seq_lengths, axis=-1), tf.float32)
#         self.seq_final_output = masked_sum / tf.maximum(seq_lengths_float, 1.0)

#         print('Transformer output (pooled):', self.seq_final_output)

#         if self.dropout > 0:
#             self.seq_final_output = tf.keras.layers.Dropout(rate=self.dropout)(self.seq_final_output,
#                                                                                training=self.training)
#     def _add_contrastive_loss(self):
#         proj_heads = []
#         for i in range(len(self.seq_final_output)):
#             h = self.seq_final_output[i]  # [batch, hidden]
#             h = tf.keras.layers.Dense(self.contrastive_proj_dim, activation='relu',
#                                        name='proj_dense1_{}'.format(i))(h)
#             h = tf.keras.layers.Dense(self.contrastive_proj_dim, activation=None,
#                                        name='proj_dense2_{}'.format(i))(h)
#             proj_heads.append(h)

#         stacked = tf.stack(proj_heads, axis=0)  # [num_views, batch, proj_dim]

#         # 根据配置选择损失类型
#         if self.use_gram_loss:
#             # GRAM 损失要求向量已归一化
#             stacked_norm = tf.nn.l2_normalize(stacked, axis=-1)
#             contrast_loss = layers.gram_contrastive_loss(
#                 stacked_norm,
#                 temperature=self.contrastive_temperature
#             )
#         else:
#             contrast_loss = layers.nt_xent_loss(
#                 stacked,
#                 temperature=self.contrastive_temperature
#             )

#         tf.losses.add_loss(contrast_loss * self.contrastive_weight)



#     def _add_postprocessing(self):
#         """Categorical arg-max prediction for disease-risk"""
#         self.y = tf.argmax(self.logits, axis=-1, output_type=tf.int32, name='class_predictions')
    
    
    
    
#支持transformer对比学习
# modeling.py
from typing import Union, List, Callable, Optional
import tensorflow as tf
import layers
import rnn_cell
from layers import TransformerEncoder

CELL_TYPES = ['LRAN', 'RAN', 'LSTM', 'GRU']

class CANTRIPModel(object):

    def __init__(self,
                 max_seq_len: int,
                 max_snapshot_size: int,
                 vocabulary_size: int,
                 observation_embedding_size: int,
                 delta_encoding_size: int,
                 num_hidden: Union[int, List[int]],
                 cell_type: str,
                 batch_size: int,
                 snapshot_encoder: Callable[['CANTRIPModel'], tf.Tensor],
                 dropout: float = 0.,
                 vocab_dropout: float = None,
                 num_classes: int = 2,
                 delta_combine: str = "concat",
                 embed_delta: bool = False,
                 rnn_highway_depth: int = 3,
                 rnn_direction='forward',
                 # 多尺度参数
                 multiscale_windows: List[int] = None,
                 multiscale_projection: bool = False,
                 # 对比学习参数
                 use_contrastive: bool = False,
                 contrastive_weight: float = 0.1,
                 contrastive_temperature: float = 0.1,
                 contrastive_proj_dim: int = 128,
                 # Transformer 参数
                 use_transformer: bool = False,
                 transformer_num_layers: int = 2,
                 transformer_num_heads: int = 4,
                 transformer_dff: int = 512,
                 # GRAM损失标志
                 use_gram_loss: bool = False):
        """
        :param multiscale_windows: list of window sizes for multi-scale aggregation.
        :param use_contrastive: if True, enable contrastive learning among multi-scale views.
        :param contrastive_weight: weight of contrastive loss.
        :param contrastive_temperature: temperature in NT-Xent loss or GRAM loss.
        :param contrastive_proj_dim: output dimension of projection head.
        :param use_gram_loss: if True, use GRAM volume-based contrastive loss; else NT-Xent.
        """
        self.max_seq_len = max_seq_len
        self.max_snapshot_size = max_snapshot_size
        self.vocabulary_size = vocabulary_size
        self.embedding_size = observation_embedding_size
        self.num_hidden = num_hidden
        self.batch_size = batch_size
        self.num_classes = num_classes
        self.delta_encoding_size = delta_encoding_size
        self.dropout = dropout
        self.vocab_dropout = vocab_dropout or dropout
        self.cell_type = cell_type
        self.delta_combine = delta_combine
        self.embed_delta = embed_delta
        self.rnn_highway_depth = rnn_highway_depth
        self.rnn_direction = rnn_direction
        self.use_gram_loss = use_gram_loss
        # 多尺度参数
        self.multiscale_windows = multiscale_windows if multiscale_windows else []
        self.multiscale_projection = multiscale_projection

        # 对比学习参数
        self.use_contrastive = use_contrastive
        self.contrastive_weight = contrastive_weight
        self.contrastive_temperature = contrastive_temperature
        self.contrastive_proj_dim = contrastive_proj_dim

        # Transformer 参数
        self.use_transformer = use_transformer
        self.transformer_num_layers = transformer_num_layers
        self.transformer_num_heads = transformer_num_heads
        self.transformer_dff = transformer_dff

        # 如果启用多尺度且 delta_combine 为 add，自动改为 concat
        if self.multiscale_windows and self.delta_combine == 'add':
            print("Multi-scale enabled: changing delta_combine from 'add' to 'concat'")
            self.delta_combine = 'concat'

        if delta_combine == 'add' and not self.embed_delta and self.embedding_size != self.delta_encoding_size:
            print("Cannot add delta embeddings of size %d to observation encodings of size %d, "
                  "setting embed_delta=True" %
                  (self.delta_encoding_size, self.embedding_size))
            self.embed_delta = True

        # Build computation graph
        with tf.variable_scope('cantrip'):
            self._add_placeholders()
            with tf.variable_scope('snapshot_encoder'):
                self.snapshot_encodings = snapshot_encoder(self)

            # 多尺度聚合：保留每个尺度的输出（如果启用对比学习）
            if self.multiscale_windows:
                with tf.variable_scope('multiscale_aggregation'):
                    multiscale_outputs = []
                    for w in self.multiscale_windows:
                        pooled = tf.nn.avg_pool1d(self.snapshot_encodings,
                                                  ksize=w,
                                                  strides=1,
                                                  padding='SAME')
                        multiscale_outputs.append(pooled)

                    if self.use_contrastive:
                        # 保留每个尺度的张量，用于后续分别处理
                        self.multiscale_outputs = multiscale_outputs  # list of [batch, seq_len, embedding_size]
                    else:
                        # 原有行为：concat 后可选投影
                        concat_enc = tf.concat(multiscale_outputs, axis=-1)
                        if self.multiscale_projection:
                            self.snapshot_encodings = tf.keras.layers.Dense(
                                units=self.embedding_size,
                                activation=None,
                                name='multiscale_projection'
                            )(concat_enc)
                        else:
                            self.snapshot_encodings = concat_enc
            else:
                # 没有多尺度时，设置一个列表便于统一处理
                self.multiscale_outputs = [self.snapshot_encodings]

            # Delta 编码
            if self.embed_delta:
                with tf.variable_scope('delta_encoder'):
                    self.delta_inputs = tf.keras.layers.Dense(units=self.embedding_size,
                                                              activation=None,
                                                              name='delta_embeddings')(self.deltas)
            else:
                self.delta_inputs = self.deltas

            # 时序编码（RNN 或 Transformer），支持多视图
            self._add_seq_encoder()

            # 分类 logits：多视图融合后进行分类（或单视图）
            if self.use_contrastive:
                # 融合三个尺度的输出（concat）
                fused = tf.concat(self.seq_final_output, axis=-1)  # [batch, hidden * num_views]
                # 可选：投影回原 embedding_size（如果 multiscale_projection 开启）
                if self.multiscale_projection:
                    fused = tf.keras.layers.Dense(units=self.embedding_size, activation='relu',
                                                  name='fusion_projection')(fused)
                main_output = fused
            else:
                main_output = self.seq_final_output

            self.logits = tf.keras.layers.Dense(units=self.num_classes,
                                                activation=None,
                                                name='class_logits')(main_output)

            # 如果启用对比学习，添加对比损失
            if self.use_contrastive:
                self._add_contrastive_loss()

        self._add_postprocessing()

    def _add_placeholders(self):
        """Add TensorFlow placeholders/feeds which are used as inputs to the model for each mini-batch"""
        self.observations = tf.placeholder(tf.int32, [self.batch_size, self.max_seq_len, self.max_snapshot_size],
                                           name="observations")
        self.deltas = tf.placeholder(tf.float32, [self.batch_size, self.max_seq_len, self.delta_encoding_size],
                                     name="deltas")
        self.snapshot_sizes = tf.placeholder(tf.int32, [self.batch_size, self.max_seq_len], name="snapshot_sizes")
        self.seq_lengths = tf.placeholder(tf.int32, [self.batch_size], name="seq_lengths")
        self.labels = tf.placeholder(tf.int32, [self.batch_size], name="labels")
        self.training = tf.placeholder(tf.bool, name="training")

    def _add_seq_encoder(self):
        """Unified sequence encoder (RNN or Transformer) supporting multiple views."""
        with tf.variable_scope('sequence'):
            # Dropout on deltas
            if self.dropout > 0:
                self.delta_inputs = tf.keras.layers.Dropout(rate=self.dropout)(self.delta_inputs,
                                                                               training=self.training)

            if self.use_contrastive:
                # 对每个尺度分别处理
                views_inputs = []
                for i, view in enumerate(self.multiscale_outputs):
                    # Combine snapshot and delta
                    if self.delta_combine == 'concat':
                        x_i = tf.concat([view, self.delta_inputs], axis=-1, name='view{}_input_concat'.format(i))
                    elif self.delta_combine == 'add':
                        x_i = view + self.delta_inputs
                    else:
                        raise ValueError("Invalid delta combination method: %s" % self.delta_combine)

                    if self.dropout > 0:
                        x_i = tf.keras.layers.Dropout(rate=self.dropout)(x_i, training=self.training)
                    views_inputs.append(x_i)

                self.seq_final_output = []  # 存放每个视图的最终表示（pooled）

                if self.use_transformer:
                    # ----- 多视图 Transformer 编码（共享权重）-----
                    d_model = views_inputs[0].shape[-1]  # 所有视图输入维度相同
                    # 创建共享的 TransformerEncoder 实例
                    transformer_enc = TransformerEncoder(
                        num_layers=self.transformer_num_layers,
                        num_heads=self.transformer_num_heads,
                        dff=self.transformer_dff,
                        d_model=d_model,
                        rate=self.dropout
                    )
                    # 对每个视图独立编码，但共享 transformer_enc 的参数
                    for i, x_i in enumerate(views_inputs):
                        encoded = transformer_enc(x_i, training=self.training)  # [batch, seq_len, d_model]
                        # 平均池化（按真实序列长度）
                        mask = tf.sequence_mask(self.seq_lengths, maxlen=tf.shape(x_i)[1], dtype=tf.float32)
                        mask = tf.expand_dims(mask, axis=-1)
                        masked_sum = tf.reduce_sum(encoded * mask, axis=1)
                        seq_len_float = tf.cast(tf.expand_dims(self.seq_lengths, axis=-1), tf.float32)
                        pooled = masked_sum / tf.maximum(seq_len_float, 1.0)
                        self.seq_final_output.append(pooled)

                    print('Transformer final outputs (multiple views):', [out.shape for out in self.seq_final_output])

                else:
                    # ----- 多视图 RNN 编码（共享权重）-----
                    _cell_types = self._get_rnn_cell_types()
                    if self.cell_type not in _cell_types:
                        raise ValueError('unsupported cell type %s', self.cell_type)
                    cell_fn = _cell_types[self.cell_type]

                    with tf.variable_scope("shared_rnn") as scope:
                        for i, x_i in enumerate(views_inputs):
                            if i > 0:
                                scope.reuse_variables()
                            if self.rnn_direction == 'bidirectional':
                                out_i = layers.bidirectional_rnn_layer(cell_fn,
                                                                       self.num_hidden, x_i, self.seq_lengths)
                            else:
                                out_i = layers.rnn_layer(cell_fn, self.num_hidden, x_i, self.seq_lengths)
                            self.seq_final_output.append(out_i)

                    print('RNN final outputs (multiple views):', [out.shape for out in self.seq_final_output])

                # 统一 dropout
                if self.dropout > 0:
                    for i in range(len(self.seq_final_output)):
                        self.seq_final_output[i] = tf.keras.layers.Dropout(rate=self.dropout)(
                            self.seq_final_output[i], training=self.training)

            else:
                # ---------- 单视图原有逻辑 ----------
                if self.delta_combine == 'concat':
                    self.x = tf.concat([self.snapshot_encodings, self.delta_inputs], axis=-1, name='rnn_input_concat')
                elif self.delta_combine == 'add':
                    self.x = self.snapshot_encodings + self.delta_inputs
                else:
                    raise ValueError("Invalid delta combination method: %s" % self.delta_combine)

                if self.dropout > 0:
                    self.x = tf.keras.layers.Dropout(rate=self.dropout)(self.x, training=self.training)

                if self.use_transformer:
                    self._add_transformer()
                else:
                    self._add_rnn()

    def _get_rnn_cell_types(self):
        return {
            'RAN': rnn_cell.RANCell,
            'RAN-LN': lambda units: rnn_cell.RANCell(units, normalize=True),
            'VHRAN': lambda units: rnn_cell.VHRANCell(units, self.embedding_size, depth=self.rnn_highway_depth),
            'VHRAN-LN': lambda units: rnn_cell.VHRANCell(units, self.embedding_size, depth=self.rnn_highway_depth,
                                                         normalize=True),
            'RHN': lambda units: rnn_cell.RHNCell(units, self.embedding_size,
                                                  depth=self.rnn_highway_depth,
                                                  is_training=self.training),
            'RHN-LN': lambda units: rnn_cell.RHNCell(units, self.embedding_size,
                                                     depth=self.rnn_highway_depth,
                                                     is_training=self.training,
                                                     normalize=True),
            'LSTM': tf.nn.rnn_cell.BasicLSTMCell,
            'LSTM-LN': tf.contrib.rnn.LayerNormBasicLSTMCell,
            'GRU': tf.nn.rnn_cell.GRUCell,
            'GRU-LN': rnn_cell.LayerNormGRUCell
        }

    def _add_rnn(self):
        """Original RNN-based sequence encoder for single view."""
        _cell_types = self._get_rnn_cell_types()
        if self.cell_type not in _cell_types:
            raise ValueError('unsupported cell type %s', self.cell_type)

        self.cell_fn = _cell_types[self.cell_type]

        if self.rnn_direction == 'bidirectional':
            self.seq_final_output = layers.bidirectional_rnn_layer(self.cell_fn,
                                                                   self.num_hidden, self.x, self.seq_lengths)
        else:
            self.seq_final_output = layers.rnn_layer(self.cell_fn, self.num_hidden, self.x, self.seq_lengths)

        print('RNN final output:', self.seq_final_output)

        if self.dropout > 0:
            self.seq_final_output = tf.keras.layers.Dropout(rate=self.dropout)(self.seq_final_output,
                                                                               training=self.training)

    def _add_transformer(self):
        """Transformer-based sequence encoder for single view."""
        d_model = self.x.shape[-1]

        mask = tf.sequence_mask(self.seq_lengths, maxlen=tf.shape(self.x)[1], dtype=tf.float32)
        mask = tf.expand_dims(mask, axis=-1)

        transformer_output = layers.transformer_encoder(
            inputs=self.x,
            num_layers=self.transformer_num_layers,
            num_heads=self.transformer_num_heads,
            dff=self.transformer_dff,
            rate=self.dropout,
            training=self.training
        )

        masked_sum = tf.reduce_sum(transformer_output * mask, axis=1)
        seq_lengths_float = tf.cast(tf.expand_dims(self.seq_lengths, axis=-1), tf.float32)
        self.seq_final_output = masked_sum / tf.maximum(seq_lengths_float, 1.0)

        print('Transformer output (pooled):', self.seq_final_output)

        if self.dropout > 0:
            self.seq_final_output = tf.keras.layers.Dropout(rate=self.dropout)(self.seq_final_output,
                                                                               training=self.training)

    def _add_contrastive_loss(self):
        """Add contrastive loss (NT-Xent or GRAM) among multi-scale views."""
        proj_heads = []
        for i in range(len(self.seq_final_output)):
            h = self.seq_final_output[i]  # [batch, hidden]
            h = tf.keras.layers.Dense(self.contrastive_proj_dim, activation='relu',
                                       name='proj_dense1_{}'.format(i))(h)
            h = tf.keras.layers.Dense(self.contrastive_proj_dim, activation=None,
                                       name='proj_dense2_{}'.format(i))(h)
            proj_heads.append(h)

        stacked = tf.stack(proj_heads, axis=0)  # [num_views, batch, proj_dim]

        # 根据配置选择损失类型
        if self.use_gram_loss:
            # GRAM 损失要求向量已归一化
            stacked_norm = tf.nn.l2_normalize(stacked, axis=-1)
            contrast_loss = layers.gram_contrastive_loss(
                stacked_norm,
                temperature=self.contrastive_temperature
            )
        else:
            contrast_loss = layers.nt_xent_loss(
                stacked,
                temperature=self.contrastive_temperature
            )

        tf.losses.add_loss(contrast_loss * self.contrastive_weight)

    def _add_postprocessing(self):
        """Categorical arg-max prediction for disease-risk"""
        self.y = tf.argmax(self.logits, axis=-1, output_type=tf.int32, name='class_predictions')
    
    

# #向量    
# from typing import Union, List, Callable, Optional
# import tensorflow as tf
# import layers
# import rnn_cell
# from layers import TransformerEncoder  # 新增导入

# CELL_TYPES = ['LRAN', 'RAN', 'LSTM', 'GRU']

# class CANTRIPModel(object):

#     def __init__(self,
#                  max_seq_len: int,
#                  max_snapshot_size: int,
#                  vocabulary_size: int,
#                  observation_embedding_size: int,
#                  delta_encoding_size: int,
#                  num_hidden: Union[int, List[int]],
#                  cell_type: str,
#                  batch_size: int,
#                  snapshot_encoder: Callable[['CANTRIPModel'], tf.Tensor],
#                  dropout: float = 0.,
#                  vocab_dropout: float = None,
#                  num_classes: int = 2,
#                  delta_combine: str = "concat",
#                  embed_delta: bool = False,
#                  rnn_highway_depth: int = 3,
#                  rnn_direction='forward',
#                  # 多尺度参数
#                  multiscale_windows: List[int] = None,
#                  multiscale_projection: bool = False,
#                  # 对比学习参数
#                  use_contrastive: bool = False,
#                  contrastive_weight: float = 0.1,
#                  contrastive_temperature: float = 0.1,
#                  contrastive_proj_dim: int = 128,
#                  # Transformer 参数
#                  use_transformer: bool = False,
#                  transformer_num_layers: int = 2,
#                  transformer_num_heads: int = 4,
#                  transformer_dff: int = 512,
#                  # 新增参数
#                  use_gram_loss: bool = False,
#                  text_vector_dim: int = None):   # 新增：文本向量维度
#         """
#         :param multiscale_windows: list of window sizes for multi-scale aggregation.
#         :param use_contrastive: if True, enable contrastive learning among multi-scale views.
#         :param contrastive_weight: weight of contrastive loss.
#         :param contrastive_temperature: temperature in NT-Xent loss.
#         :param contrastive_proj_dim: output dimension of projection head.
#         :param text_vector_dim: dimension of precomputed text vectors (e.g., 768). If None, text vectors are not used.
#         """
#         self.max_seq_len = max_seq_len
#         self.max_snapshot_size = max_snapshot_size
#         self.vocabulary_size = vocabulary_size
#         self.embedding_size = observation_embedding_size
#         self.num_hidden = num_hidden
#         self.batch_size = batch_size
#         self.num_classes = num_classes
#         self.delta_encoding_size = delta_encoding_size
#         self.dropout = dropout
#         self.vocab_dropout = vocab_dropout or dropout
#         self.cell_type = cell_type
#         self.delta_combine = delta_combine
#         self.embed_delta = embed_delta
#         self.rnn_highway_depth = rnn_highway_depth
#         self.rnn_direction = rnn_direction
#         self.use_gram_loss = use_gram_loss
#         # 多尺度参数
#         self.multiscale_windows = multiscale_windows if multiscale_windows else []
#         self.multiscale_projection = multiscale_projection

#         # 对比学习参数
#         self.use_contrastive = use_contrastive
#         self.contrastive_weight = contrastive_weight
#         self.contrastive_temperature = contrastive_temperature
#         self.contrastive_proj_dim = contrastive_proj_dim

#         # Transformer 参数
#         self.use_transformer = use_transformer
#         self.transformer_num_layers = transformer_num_layers
#         self.transformer_num_heads = transformer_num_heads
#         self.transformer_dff = transformer_dff

#         # 文本向量参数
#         self.text_vector_dim = text_vector_dim

#         # 如果启用了文本向量且 delta_combine 为 add，强制改为 concat 以避免维度不匹配
#         if self.text_vector_dim is not None and self.delta_combine == 'add':
#             print("Warning: text vectors are enabled and delta_combine='add' may cause dimension mismatch. "
#                   "Setting delta_combine='concat' to avoid issues.")
#             self.delta_combine = 'concat'

#         # 如果启用多尺度且 delta_combine 为 add，自动改为 concat
#         if self.multiscale_windows and self.delta_combine == 'add':
#             print("Multi-scale enabled: changing delta_combine from 'add' to 'concat'")
#             self.delta_combine = 'concat'

#         if delta_combine == 'add' and not self.embed_delta and self.embedding_size != self.delta_encoding_size:
#             print("Cannot add delta embeddings of size %d to observation encodings of size %d, "
#                   "setting embed_delta=True" %
#                   (self.delta_encoding_size, self.embedding_size))
#             self.embed_delta = True

#         # Build computation graph
#         with tf.variable_scope('cantrip'):
#             self._add_placeholders()
#             with tf.variable_scope('snapshot_encoder'):
#                 self.snapshot_encodings = snapshot_encoder(self)

#             # ========== 融合文本向量 ==========
#             if self.text_vector_dim is not None and self.text_vectors is not None:
#                 with tf.variable_scope('text_projection'):
#                     # 将文本向量投影到与 snapshot_encodings 相同维度
#                     text_proj = tf.keras.layers.Dense(self.embedding_size, activation=None, name='text_proj')(self.text_vectors)
#                 # 拼接
#                 self.snapshot_encodings = tf.concat([self.snapshot_encodings, text_proj], axis=-1)
#                 print("Text vectors projected and concatenated. New snapshot_encodings shape:", self.snapshot_encodings.shape)
#             # =================================

#             # 多尺度聚合：保留每个尺度的输出（如果启用对比学习）
#             if self.multiscale_windows:
#                 with tf.variable_scope('multiscale_aggregation'):
#                     multiscale_outputs = []
#                     for w in self.multiscale_windows:
#                         pooled = tf.nn.avg_pool1d(self.snapshot_encodings,
#                                                   ksize=w,
#                                                   strides=1,
#                                                   padding='SAME')
#                         multiscale_outputs.append(pooled)

#                     if self.use_contrastive:
#                         # 保留每个尺度的张量，用于后续分别处理
#                         self.multiscale_outputs = multiscale_outputs  # list of [batch, seq_len, embedding_size]
#                         # 如果需要投影，可以在此处对每个尺度单独投影，但为了简化，暂不投影
#                     else:
#                         # 原有行为：concat 后可选投影
#                         concat_enc = tf.concat(multiscale_outputs, axis=-1)
#                         if self.multiscale_projection:
#                             self.snapshot_encodings = tf.keras.layers.Dense(
#                                 units=self.embedding_size,
#                                 activation=None,
#                                 name='multiscale_projection'
#                             )(concat_enc)
#                         else:
#                             self.snapshot_encodings = concat_enc
#             else:
#                 # 没有多尺度时，设置一个列表便于统一处理
#                 self.multiscale_outputs = [self.snapshot_encodings]

#             # Delta 编码
#             if self.embed_delta:
#                 with tf.variable_scope('delta_encoder'):
#                     self.delta_inputs = tf.keras.layers.Dense(units=self.embedding_size,
#                                                               activation=None,
#                                                               name='delta_embeddings')(self.deltas)
#             else:
#                 self.delta_inputs = self.deltas

#             # 时序编码（RNN 或 Transformer）
#             self._add_seq_encoder()

#             # 分类 logits 使用第一个视图的输出（或者平均）
#             # 注意：如果使用对比学习，self.seq_final_output 是一个列表
#             if self.use_contrastive:
#                 # 可以使用第一个视图或所有视图的平均进行分类
#                 main_output = self.seq_final_output[0]  # 简单使用第一个视图
#             else:
#                 main_output = self.seq_final_output

#             self.logits = tf.keras.layers.Dense(units=self.num_classes,
#                                                 activation=None,
#                                                 name='class_logits')(main_output)

#             # 如果启用对比学习，添加对比损失
#             if self.use_contrastive:
#                 self._add_contrastive_loss()

#         self._add_postprocessing()

#     def _add_placeholders(self):
#         """Add TensorFlow placeholders/feeds which are used as inputs to the model for each mini-batch"""
#         self.observations = tf.placeholder(tf.int32, [self.batch_size, self.max_seq_len, self.max_snapshot_size],
#                                            name="observations")
#         self.deltas = tf.placeholder(tf.float32, [self.batch_size, self.max_seq_len, self.delta_encoding_size],
#                                      name="deltas")
#         self.snapshot_sizes = tf.placeholder(tf.int32, [self.batch_size, self.max_seq_len], name="snapshot_sizes")
#         self.seq_lengths = tf.placeholder(tf.int32, [self.batch_size], name="seq_lengths")
#         self.labels = tf.placeholder(tf.int32, [self.batch_size], name="labels")
#         self.training = tf.placeholder(tf.bool, name="training")
#         # 添加文本向量占位符
#         if self.text_vector_dim is not None:
#             self.text_vectors = tf.placeholder(tf.float32, [self.batch_size, self.max_seq_len, self.text_vector_dim],
#                                                name="text_vectors")
#         else:
#             self.text_vectors = None

#     def _add_seq_encoder(self):
#         """Unified sequence encoder (RNN or Transformer) supporting multiple views."""
#         with tf.variable_scope('sequence'):
#             # Dropout on deltas
#             if self.dropout > 0:
#                 self.delta_inputs = tf.keras.layers.Dropout(rate=self.dropout)(self.delta_inputs,
#                                                                                training=self.training)

#             if self.use_contrastive:
#                 # 对每个尺度分别处理
#                 views_inputs = []
#                 for i, view in enumerate(self.multiscale_outputs):
#                     # Combine snapshot and delta
#                     if self.delta_combine == 'concat':
#                         x_i = tf.concat([view, self.delta_inputs], axis=-1, name='view{}_input_concat'.format(i))
#                     elif self.delta_combine == 'add':
#                         x_i = view + self.delta_inputs
#                     else:
#                         raise ValueError("Invalid delta combination method: %s" % self.delta_combine)

#                     if self.dropout > 0:
#                         x_i = tf.keras.layers.Dropout(rate=self.dropout)(x_i, training=self.training)
#                     views_inputs.append(x_i)

#                 # 对每个视图运行时序编码（共享 RNN 权重）
#                 if self.use_transformer:
#                     raise NotImplementedError("Contrastive learning with Transformer not implemented in this version.")
#                 else:
#                     self.seq_final_output = []  # 存放每个视图的最终表示
#                     # 获取 RNN cell 函数
#                     _cell_types = self._get_rnn_cell_types()
#                     if self.cell_type not in _cell_types:
#                         raise ValueError('unsupported cell type %s', self.cell_type)
#                     cell_fn = _cell_types[self.cell_type]

#                     # 为所有视图创建共享的 RNN 层
#                     # 使用 variable_scope 并设置 reuse 来共享权重
#                     with tf.variable_scope("shared_rnn") as scope:
#                         for i, x_i in enumerate(views_inputs):
#                             if i > 0:
#                                 scope.reuse_variables()
#                             if self.rnn_direction == 'bidirectional':
#                                 out_i = layers.bidirectional_rnn_layer(cell_fn,
#                                                                        self.num_hidden, x_i, self.seq_lengths)
#                             else:
#                                 out_i = layers.rnn_layer(cell_fn, self.num_hidden, x_i, self.seq_lengths)
#                             self.seq_final_output.append(out_i)

#                     print('RNN final outputs (multiple views):', [out.shape for out in self.seq_final_output])

#                     if self.dropout > 0:
#                         for i in range(len(self.seq_final_output)):
#                             self.seq_final_output[i] = tf.keras.layers.Dropout(rate=self.dropout)(
#                                 self.seq_final_output[i], training=self.training)
#             else:
#                 # 单视图原有逻辑
#                 if self.delta_combine == 'concat':
#                     self.x = tf.concat([self.snapshot_encodings, self.delta_inputs], axis=-1, name='rnn_input_concat')
#                 elif self.delta_combine == 'add':
#                     self.x = self.snapshot_encodings + self.delta_inputs
#                 else:
#                     raise ValueError("Invalid delta combination method: %s" % self.delta_combine)

#                 if self.dropout > 0:
#                     self.x = tf.keras.layers.Dropout(rate=self.dropout)(self.x, training=self.training)

#                 if self.use_transformer:
#                     self._add_transformer()
#                 else:
#                     self._add_rnn()

#     def _get_rnn_cell_types(self):
#         return {
#             'RAN': rnn_cell.RANCell,
#             'RAN-LN': lambda units: rnn_cell.RANCell(units, normalize=True),
#             'VHRAN': lambda units: rnn_cell.VHRANCell(units, self.embedding_size, depth=self.rnn_highway_depth),
#             'VHRAN-LN': lambda units: rnn_cell.VHRANCell(units, self.embedding_size, depth=self.rnn_highway_depth,
#                                                          normalize=True),
#             'RHN': lambda units: rnn_cell.RHNCell(units, self.embedding_size,
#                                                   depth=self.rnn_highway_depth,
#                                                   is_training=self.training),
#             'RHN-LN': lambda units: rnn_cell.RHNCell(units, self.embedding_size,
#                                                      depth=self.rnn_highway_depth,
#                                                      is_training=self.training,
#                                                      normalize=True),
#             'LSTM': tf.nn.rnn_cell.BasicLSTMCell,
#             'LSTM-LN': tf.contrib.rnn.LayerNormBasicLSTMCell,
#             'GRU': tf.nn.rnn_cell.GRUCell,
#             'GRU-LN': rnn_cell.LayerNormGRUCell
#         }

#     def _add_rnn(self):
#         """Original RNN-based sequence encoder for single view."""
#         _cell_types = self._get_rnn_cell_types()
#         if self.cell_type not in _cell_types:
#             raise ValueError('unsupported cell type %s', self.cell_type)

#         self.cell_fn = _cell_types[self.cell_type]

#         if self.rnn_direction == 'bidirectional':
#             self.seq_final_output = layers.bidirectional_rnn_layer(self.cell_fn,
#                                                                    self.num_hidden, self.x, self.seq_lengths)
#         else:
#             self.seq_final_output = layers.rnn_layer(self.cell_fn, self.num_hidden, self.x, self.seq_lengths)

#         print('RNN final output:', self.seq_final_output)

#         if self.dropout > 0:
#             self.seq_final_output = tf.keras.layers.Dropout(rate=self.dropout)(self.seq_final_output,
#                                                                                training=self.training)

#     def _add_transformer(self):
#         """Transformer-based sequence encoder for single view."""
#         d_model = self.x.shape[-1]

#         mask = tf.sequence_mask(self.seq_lengths, maxlen=tf.shape(self.x)[1], dtype=tf.float32)
#         mask = tf.expand_dims(mask, axis=-1)

#         transformer_output = layers.transformer_encoder(
#             inputs=self.x,
#             num_layers=self.transformer_num_layers,
#             num_heads=self.transformer_num_heads,
#             dff=self.transformer_dff,
#             rate=self.dropout,
#             training=self.training
#         )

#         masked_sum = tf.reduce_sum(transformer_output * mask, axis=1)
#         seq_lengths_float = tf.cast(tf.expand_dims(self.seq_lengths, axis=-1), tf.float32)
#         self.seq_final_output = masked_sum / tf.maximum(seq_lengths_float, 1.0)

#         print('Transformer output (pooled):', self.seq_final_output)

#         if self.dropout > 0:
#             self.seq_final_output = tf.keras.layers.Dropout(rate=self.dropout)(self.seq_final_output,
#                                                                                training=self.training)
#     def _add_contrastive_loss(self):
#         proj_heads = []
#         for i in range(len(self.seq_final_output)):
#             h = self.seq_final_output[i]  # [batch, hidden]
#             h = tf.keras.layers.Dense(self.contrastive_proj_dim, activation='relu',
#                                        name='proj_dense1_{}'.format(i))(h)
#             h = tf.keras.layers.Dense(self.contrastive_proj_dim, activation=None,
#                                        name='proj_dense2_{}'.format(i))(h)
#             proj_heads.append(h)

#         stacked = tf.stack(proj_heads, axis=0)  # [num_views, batch, proj_dim]

#         # 根据配置选择损失类型
#         if self.use_gram_loss:
#             # GRAM 损失要求向量已归一化
#             stacked_norm = tf.nn.l2_normalize(stacked, axis=-1)
#             contrast_loss = layers.gram_contrastive_loss(
#                 stacked_norm,
#                 temperature=self.contrastive_temperature
#             )
#         else:
#             contrast_loss = layers.nt_xent_loss(
#                 stacked,
#                 temperature=self.contrastive_temperature
#             )

#         tf.losses.add_loss(contrast_loss * self.contrastive_weight)

#     def _add_postprocessing(self):
#         """Categorical arg-max prediction for disease-risk"""
#         self.y = tf.argmax(self.logits, axis=-1, output_type=tf.int32, name='class_predictions')



