"""Train MTCANet with prediction-time-safe multi-scale inputs.

The implementation follows the paper's core path:

* choose the latest prediction snapshot 24--96 hours before the label/reference
  time and discard every later observation;
* mean-pool UMLS concepts in right-aligned 1, 3, and 7 day windows;
* encode each scale independently, optionally add a cutoff-safe clinical-text
  token, and fuse the four tokens with a Transformer;
* optimize focal classification loss together with bidirectional hierarchical
  InfoNCE and cross-scale Gramian alignment.

Admission-level text vectors are disabled by default.  Existing feature CSVs do
not carry their own note timestamps, so they cannot prove that every source note
precedes the sample-specific prediction time selected here.
"""

import argparse
import csv
import json
import os
import random
from collections import Counter
from datetime import datetime, timedelta

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


SPLITS = ("train", "devel", "test")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default=os.path.join("data", "haki"))
    parser.add_argument("--output_dir", default="out_mtcanet_haki")
    parser.add_argument("--windows", nargs="+", type=int, default=[1, 3, 7])
    parser.add_argument("--min_pred_hours", type=float, default=24.0)
    parser.add_argument("--max_pred_hours", type=float, default=96.0)
    parser.add_argument(
        "--prediction_time_mode",
        choices=("latest_snapshot", "label_minus_min"),
        default="latest_snapshot",
        help=(
            "Use the paper's latest eligible snapshot, or use label/reference time "
            "minus min_pred_hours so precomputed label-cutoff text is exactly aligned."
        ),
    )
    parser.add_argument("--vocab_size", type=int, default=2048)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--projection_dim", type=int, default=128)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dff", type=int, default=256)
    parser.add_argument(
        "--structured_encoder",
        choices=("dense", "shared_dense", "partial_shared_dense", "concept_transformer"),
        default="dense",
    )
    parser.add_argument("--structured_top_k", type=int, default=32)
    parser.add_argument("--structured_layers", type=int, default=1)
    parser.add_argument("--adapter_dim", type=int, default=32)
    parser.add_argument(
        "--fusion_pooling", choices=("mean", "cls", "attention"), default="mean")
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--batch_size", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--end_learning_rate", type=float, default=1e-6)
    parser.add_argument("--focal_alpha", type=float, default=0.75)
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--contrastive_weight", type=float, default=0.1)
    parser.add_argument("--gram_weight", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--class_weighted", action="store_true")
    parser.add_argument(
        "--text_features",
        nargs="*",
        default=[],
        help="Optional admission-level text-vector CSVs (subject_id, hadm_id, features...).",
    )
    parser.add_argument(
        "--allow_admission_level_text",
        action="store_true",
        help=(
            "Acknowledge that supplied admission-level vectors were generated only "
            "from notes charted at or before each sample's selected prediction time."
        ),
    )
    args = parser.parse_args()
    if args.windows != [1, 3, 7]:
        raise ValueError("The paper-matched configuration requires --windows 1 3 7")
    if args.min_pred_hours < 0 or args.max_pred_hours < args.min_pred_hours:
        raise ValueError("Invalid prediction horizon")
    if args.text_features and not args.allow_admission_level_text:
        raise ValueError(
            "Text vectors have no timestamp audit trail. Omit --text_features, or "
            "use --allow_admission_level_text only after generating them at each "
            "sample's selected prediction time."
        )
    return args


def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def parse_datetime(value):
    value = value.strip()
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        if "." not in value:
            raise
        head, fraction = value.split(".", 1)
        return datetime.fromisoformat(head + "." + fraction[:6])


def load_records(data_dir, split, min_hours, max_hours, prediction_time_mode):
    records = {}
    order = []
    label_path = os.path.join(data_dir, split + ".labels.csv")
    with open(label_path, newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            hadm_id = str(int(row["hadm_id"]))
            records[hadm_id] = {
                "subject_id": str(int(row["subject_id"])),
                "hadm_id": hadm_id,
                "label": int(row["label"]),
                "reference_time": parse_datetime(row["timestamp"]),
                "snapshots": {},
            }
            order.append(hadm_id)

    chronology_path = os.path.join(data_dir, split + ".chronologies.csv")
    with open(chronology_path, newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            hadm_id = str(int(row["hadm_id"]))
            if hadm_id not in records:
                continue
            timestamp = parse_datetime(row["timestamp"])
            # This early check prevents even temporarily retaining future rows.
            if timestamp > records[hadm_id]["reference_time"]:
                continue
            observations = row["observations"].split()
            records[hadm_id]["snapshots"].setdefault(timestamp, []).extend(observations)

    selected = []
    dropped_no_prediction_time = 0
    for hadm_id in order:
        record = records[hadm_id]
        event_time = record["reference_time"]
        if prediction_time_mode == "label_minus_min":
            prediction_time = event_time - timedelta(hours=min_hours)
            if not any(
                timestamp <= prediction_time for timestamp in record["snapshots"]
            ):
                dropped_no_prediction_time += 1
                continue
        else:
            eligible = [
                timestamp
                for timestamp in record["snapshots"]
                if min_hours
                <= (event_time - timestamp).total_seconds() / 3600.0
                <= max_hours
            ]
            if not eligible:
                dropped_no_prediction_time += 1
                continue
            prediction_time = max(eligible)
        record["prediction_time"] = prediction_time
        record["horizon_hours"] = (
            event_time - prediction_time
        ).total_seconds() / 3600.0
        # The invariant the user requested: at 08:00, nothing after 08:00 remains.
        record["snapshots"] = sorted(
            (timestamp, values)
            for timestamp, values in record["snapshots"].items()
            if timestamp <= prediction_time
        )
        selected.append(record)

    return selected, dropped_no_prediction_time


def build_vocabulary(records, size):
    counts = Counter()
    for record in records:
        for _, observations in record["snapshots"]:
            counts.update(observations)
    return {
        concept: index
        for index, (concept, _) in enumerate(counts.most_common(size))
    }


def load_text_tables(data_dir, paths):
    tables = []
    dimensions = []
    for value in paths:
        path = value if os.path.isabs(value) else os.path.join(data_dir, value)
        table = {}
        with open(path, "r", encoding="utf-8-sig", errors="replace") as source:
            header = source.readline().rstrip("\r\n").split(",")
            dimension = len(header) - 2
            for line_number, line in enumerate(source, 2):
                identifiers = line.split(",", 2)
                if len(identifiers) != 3:
                    continue
                subject_id, hadm_id, values = identifiers
                vector = np.fromstring(values, sep=",", dtype=np.float32)
                if len(vector) != dimension:
                    raise ValueError(
                        "%s:%d has %d values; expected %d"
                        % (path, line_number, len(vector), dimension)
                    )
                table[(str(int(subject_id)), str(int(hadm_id)))] = vector
        tables.append(table)
        dimensions.append(dimension)
    return tables, dimensions


def vectorize(records, vocabulary, windows, text_tables, text_dimensions):
    scale_features = np.zeros(
        (len(records), len(windows), len(vocabulary)), dtype=np.float32
    )
    text_dimension = max(sum(text_dimensions), 1)
    text_features = np.zeros((len(records), text_dimension), dtype=np.float32)
    text_present = np.zeros((len(records), 1), dtype=np.float32)
    labels = np.asarray([record["label"] for record in records], dtype=np.float32)
    metadata = []

    for row, record in enumerate(records):
        cutoff = record["prediction_time"]
        metadata.append(
            (
                record["subject_id"],
                record["hadm_id"],
                cutoff.isoformat(sep=" "),
                record["reference_time"].isoformat(sep=" "),
                record["horizon_hours"],
            )
        )
        for scale, days in enumerate(windows):
            window_start = cutoff - timedelta(days=days)
            snapshots = [
                observations
                for timestamp, observations in record["snapshots"]
                if window_start <= timestamp <= cutoff
            ]
            if not snapshots:
                continue
            for observations in snapshots:
                concept_ids = {
                    vocabulary[concept]
                    for concept in observations
                    if concept in vocabulary
                }
                if concept_ids:
                    scale_features[row, scale, list(concept_ids)] += 1.0
            scale_features[row, scale] /= float(len(snapshots))

        offset = 0
        key = (record["subject_id"], record["hadm_id"])
        for table, dimension in zip(text_tables, text_dimensions):
            value = table.get(key)
            if value is not None:
                text_features[row, offset : offset + dimension] = value
                text_present[row, 0] = 1.0
            offset += dimension

    return scale_features, text_features, text_present, labels, metadata


def standardize_optional_text(train, devel, test, train_present):
    present = train_present[:, 0] > 0
    if not np.any(present):
        return train, devel, test
    mean = train[present].mean(axis=0, keepdims=True)
    std = train[present].std(axis=0, keepdims=True)
    std[std < 1e-5] = 1.0
    return (train - mean) / std, (devel - mean) / std, (test - mean) / std


def transformer_block(x, valid_mask, args, name):
    attention_mask = tf.keras.layers.Lambda(
        lambda value: tf.logical_and(value[:, :, None], value[:, None, :]),
        name=name + "_mask",
    )(valid_mask)
    normalized = tf.keras.layers.LayerNormalization(epsilon=1e-6)(x)
    attended = tf.keras.layers.MultiHeadAttention(
        num_heads=args.num_heads,
        key_dim=args.d_model // args.num_heads,
        dropout=args.dropout,
        name=name + "_attention",
    )(normalized, normalized, attention_mask=attention_mask)
    x = tf.keras.layers.Add()([x, tf.keras.layers.Dropout(args.dropout)(attended)])
    normalized = tf.keras.layers.LayerNormalization(epsilon=1e-6)(x)
    projected = tf.keras.layers.Dense(args.dff, activation=tf.nn.gelu)(normalized)
    projected = tf.keras.layers.Dropout(args.dropout)(projected)
    projected = tf.keras.layers.Dense(args.d_model)(projected)
    return tf.keras.layers.Add()([x, tf.keras.layers.Dropout(args.dropout)(projected)])


def pairwise_alignment(left, right, temperature):
    logits = tf.matmul(left, right, transpose_b=True) / temperature
    labels = tf.range(tf.shape(logits)[0])
    d2a = tf.reduce_mean(
        tf.keras.losses.sparse_categorical_crossentropy(
            labels, logits, from_logits=True
        )
    )
    a2d = tf.reduce_mean(
        tf.keras.losses.sparse_categorical_crossentropy(
            labels, tf.transpose(logits), from_logits=True
        )
    )
    return d2a + a2d


def concept_transformer_representations(structured, args, vocab_size):
    """Encode the most active concepts at every scale with shared attention."""
    top_k = min(args.structured_top_k, vocab_size)
    concept_embedding = tf.keras.layers.Embedding(
        vocab_size, args.d_model, name="shared_concept_embedding")
    cls_embedding = tf.keras.layers.Embedding(
        1, args.d_model, name="shared_scale_cls")
    value_projection = tf.keras.layers.Dense(
        args.d_model, use_bias=False, name="shared_value_projection")
    norms_1 = [
        tf.keras.layers.LayerNormalization(epsilon=1e-6,
                                            name="structured_norm1_%d" % (i + 1))
        for i in range(args.structured_layers)
    ]
    attentions = [
        tf.keras.layers.MultiHeadAttention(
            num_heads=args.num_heads,
            key_dim=args.d_model // args.num_heads,
            dropout=args.dropout,
            name="shared_structured_attention_%d" % (i + 1),
        ) for i in range(args.structured_layers)
    ]
    norms_2 = [
        tf.keras.layers.LayerNormalization(epsilon=1e-6,
                                            name="structured_norm2_%d" % (i + 1))
        for i in range(args.structured_layers)
    ]
    feed_forward_1 = [
        tf.keras.layers.Dense(args.dff, activation=tf.nn.gelu,
                              name="shared_structured_ff1_%d" % (i + 1))
        for i in range(args.structured_layers)
    ]
    feed_forward_2 = [
        tf.keras.layers.Dense(args.d_model,
                              name="shared_structured_ff2_%d" % (i + 1))
        for i in range(args.structured_layers)
    ]
    representations = []
    for scale in range(3):
        values = tf.keras.layers.Lambda(
            lambda tensor, index=scale: tensor[:, index, :],
            name="select_scale_%d" % (scale + 1),
        )(structured)
        top_values, top_indices = tf.keras.layers.Lambda(
            lambda tensor: tf.math.top_k(tensor, k=top_k, sorted=True),
            name="top_concepts_%d" % (scale + 1),
        )(values)
        embedded = concept_embedding(top_indices)
        magnitude = tf.keras.layers.Lambda(
            lambda tensor: tf.math.log1p(tensor)[..., None],
            name="concept_magnitude_%d" % (scale + 1),
        )(top_values)
        tokens = tf.keras.layers.Add()([
            embedded, value_projection(magnitude)
        ])
        cls_indices = tf.keras.layers.Lambda(
            lambda tensor: tf.zeros_like(tensor[:, :1], dtype=tf.int32),
            name="cls_index_%d" % (scale + 1),
        )(top_indices)
        tokens = tf.keras.layers.Concatenate(axis=1)([
            cls_embedding(cls_indices), tokens
        ])
        valid = tf.keras.layers.Lambda(
            lambda tensor: tf.concat([
                tf.ones_like(tensor[:, :1], dtype=tf.bool), tensor > 0
            ], axis=1),
            name="structured_mask_%d" % (scale + 1),
        )(top_values)
        attention_mask = tf.keras.layers.Lambda(
            lambda tensor: tf.logical_and(tensor[:, :, None], tensor[:, None, :]),
            name="structured_attention_mask_%d" % (scale + 1),
        )(valid)
        x = tf.keras.layers.Dropout(args.dropout)(tokens)
        for layer in range(args.structured_layers):
            normalized = norms_1[layer](x)
            attended = attentions[layer](
                normalized, normalized, attention_mask=attention_mask)
            x = tf.keras.layers.Add()([
                x, tf.keras.layers.Dropout(args.dropout)(attended)
            ])
            normalized = norms_2[layer](x)
            projected = feed_forward_1[layer](normalized)
            projected = tf.keras.layers.Dropout(args.dropout)(projected)
            projected = feed_forward_2[layer](projected)
            x = tf.keras.layers.Add()([
                x, tf.keras.layers.Dropout(args.dropout)(projected)
            ])
        representations.append(tf.keras.layers.Lambda(
            lambda tensor: tensor[:, 0, :],
            name="structured_cls_%d" % (scale + 1),
        )(x))
    return representations


def build_model(args, vocab_size, text_dimension):
    structured = tf.keras.Input(
        (3, vocab_size), dtype=tf.float32, name="structured_scales"
    )
    text = tf.keras.Input((text_dimension,), dtype=tf.float32, name="clinical_text")
    text_present = tf.keras.Input((1,), dtype=tf.float32, name="text_present")

    scale_representations = []
    scale_tokens = []
    normalized_embeddings = []
    if args.structured_encoder == "concept_transformer":
        scale_representations = concept_transformer_representations(
            structured, args, vocab_size)
    elif args.structured_encoder == "shared_dense":
        shared_encoder = tf.keras.layers.Dense(
            args.d_model, activation=tf.nn.gelu, name="shared_scale_encoder")
        shared_normalization = tf.keras.layers.LayerNormalization(
            epsilon=1e-6, name="shared_scale_normalization")
        for scale in range(3):
            values = tf.keras.layers.Lambda(
                lambda tensor, index=scale: tensor[:, index, :],
                name="select_scale_%d" % (scale + 1),
            )(structured)
            encoded = shared_encoder(values)
            encoded = tf.keras.layers.Dropout(args.dropout)(encoded)
            scale_representations.append(shared_normalization(encoded))
    elif args.structured_encoder == "partial_shared_dense":
        shared_encoder = tf.keras.layers.Dense(
            args.d_model, activation=tf.nn.gelu, name="shared_scale_encoder")
        for scale in range(3):
            values = tf.keras.layers.Lambda(
                lambda tensor, index=scale: tensor[:, index, :],
                name="select_scale_%d" % (scale + 1),
            )(structured)
            shared = shared_encoder(values)
            adapted = tf.keras.layers.Dense(
                args.adapter_dim, activation=tf.nn.gelu,
                name="scale_adapter_down_%d" % (scale + 1))(shared)
            adapted = tf.keras.layers.Dropout(args.dropout)(adapted)
            adapted = tf.keras.layers.Dense(
                args.d_model, name="scale_adapter_up_%d" % (scale + 1))(adapted)
            encoded = tf.keras.layers.Add(name="scale_adapter_residual_%d" % (scale + 1))(
                [shared, adapted])
            encoded = tf.keras.layers.Dropout(args.dropout)(encoded)
            encoded = tf.keras.layers.LayerNormalization(
                epsilon=1e-6, name="scale_adapter_norm_%d" % (scale + 1))(encoded)
            scale_representations.append(encoded)
    else:
        for scale in range(3):
            values = tf.keras.layers.Lambda(
                lambda tensor, index=scale: tensor[:, index, :],
                name="select_scale_%d" % (scale + 1),
            )(structured)
            encoded = tf.keras.layers.Dense(
                args.d_model,
                activation=tf.nn.gelu,
                name="scale_encoder_%d" % (scale + 1),
            )(values)
            encoded = tf.keras.layers.Dropout(args.dropout)(encoded)
            encoded = tf.keras.layers.LayerNormalization(epsilon=1e-6)(encoded)
            scale_representations.append(encoded)
    for scale, encoded in enumerate(scale_representations):
        token = tf.keras.layers.Dense(
            args.d_model, name="scale_projection_%d" % (scale + 1)
        )(encoded)
        scale_tokens.append(tf.keras.layers.Reshape((1, args.d_model))(token))
        projected = tf.keras.layers.Dense(
            args.projection_dim,
            name="contrastive_projection_%d" % (scale + 1),
        )(encoded)
        normalized_embeddings.append(
            tf.keras.layers.Lambda(
                lambda value: tf.math.l2_normalize(value, axis=1),
                name="contrastive_normalize_%d" % (scale + 1),
            )(projected)
        )

    text_token = tf.keras.layers.Dense(
        args.d_model, activation=tf.nn.gelu, name="clinical_text_projection"
    )(text)
    text_token = tf.keras.layers.Reshape((1, args.d_model))(text_token)
    fusion_tokens = [text_token] + scale_tokens
    if args.fusion_pooling == "cls":
        cls_index = tf.keras.layers.Lambda(
            lambda present: tf.zeros_like(present, dtype=tf.int32),
            name="fusion_cls_index",
        )(text_present)
        cls_token = tf.keras.layers.Embedding(
            1, args.d_model, name="fusion_cls_embedding")(cls_index)
        fusion_tokens = [cls_token] + fusion_tokens
    tokens = tf.keras.layers.Concatenate(axis=1)(fusion_tokens)
    tokens = tf.keras.layers.LayerNormalization(epsilon=1e-6, name="fusion_norm")(
        tokens
    )
    token_count = 5 if args.fusion_pooling == "cls" else 4
    positions = tf.keras.layers.Embedding(
        token_count, args.d_model, name="token_positions")(
        tf.range(token_count)
    )
    positions = tf.keras.layers.Lambda(lambda value: value[None, :, :])(positions)
    tokens = tf.keras.layers.Add()([tokens, positions])
    tokens = tf.keras.layers.Dropout(args.dropout)(tokens)

    if args.fusion_pooling == "cls":
        valid_mask = tf.keras.layers.Lambda(
            lambda present: tf.concat(
                [tf.ones_like(present, dtype=tf.bool),
                 tf.cast(present > 0, tf.bool),
                 tf.ones_like(present, dtype=tf.bool),
                 tf.ones_like(present, dtype=tf.bool),
                 tf.ones_like(present, dtype=tf.bool)], axis=1),
            name="fusion_valid_mask",
        )(text_present)
    else:
        valid_mask = tf.keras.layers.Lambda(
            lambda present: tf.concat(
                [tf.cast(present > 0, tf.bool),
                 tf.ones_like(present, dtype=tf.bool),
                 tf.ones_like(present, dtype=tf.bool),
                 tf.ones_like(present, dtype=tf.bool)], axis=1),
            name="fusion_valid_mask",
        )(text_present)
    for layer in range(args.num_layers):
        tokens = transformer_block(
            tokens, valid_mask, args, "transformer_%d" % (layer + 1)
        )

    if args.fusion_pooling == "cls":
        pooled = tf.keras.layers.Lambda(
            lambda tensor: tensor[:, 0, :], name="admission_pool")(tokens)
    elif args.fusion_pooling == "attention":
        pool_logits = tf.keras.layers.Dense(
            1, use_bias=False, name="admission_attention_score")(tokens)
        pool_logits = tf.keras.layers.Lambda(
            lambda items: tf.squeeze(items[0], axis=-1)
            + (1.0 - tf.cast(items[1], items[0].dtype)) * -1e9,
            name="admission_attention_mask",
        )([pool_logits, valid_mask])
        pool_weights = tf.keras.layers.Softmax(
            axis=1, name="admission_attention_weights")(pool_logits)
        pooled = tf.keras.layers.Lambda(
            lambda items: tf.reduce_sum(items[0] * items[1][:, :, None], axis=1),
            name="admission_pool",
        )([tokens, pool_weights])
    else:
        masked_tokens = tf.keras.layers.Lambda(
            lambda items: items[0] * tf.cast(items[1][:, :, None], items[0].dtype)
        )([tokens, valid_mask])
        pooled = tf.keras.layers.Lambda(
            lambda items: tf.reduce_sum(items[0], axis=1)
            / tf.maximum(
                tf.reduce_sum(tf.cast(items[1], items[0].dtype), axis=1, keepdims=True),
                1.0,
            ),
            name="admission_pool",
        )([masked_tokens, valid_mask])
    pooled = tf.keras.layers.LayerNormalization(epsilon=1e-6)(pooled)
    pooled = tf.keras.layers.Dense(args.d_model, activation=tf.nn.gelu)(pooled)
    pooled = tf.keras.layers.Dropout(args.dropout)(pooled)
    risk = tf.keras.layers.Dense(1, activation="sigmoid", name="risk")(pooled)

    pairs = ((0, 1), (1, 2), (0, 2))
    hnce = tf.add_n(
        [
            pairwise_alignment(
                normalized_embeddings[left],
                normalized_embeddings[right],
                args.temperature,
            )
            for left, right in pairs
        ]
    ) / float(len(pairs))

    gram_projection = tf.keras.layers.Dense(
        args.projection_dim, use_bias=False, name="gramian_projection"
    )
    gram_matrices = []
    for embedding in normalized_embeddings:
        geometric = gram_projection(embedding)
        batch_size = tf.cast(tf.shape(geometric)[0], geometric.dtype)
        gram_matrices.append(
            tf.matmul(geometric, geometric, transpose_a=True) / batch_size
        )
    gram = tf.add_n(
        [
            tf.reduce_sum(tf.square(gram_matrices[left] - gram_matrices[right]))
            for left, right in pairs
        ]
    ) / float(len(pairs))
    alignment = hnce + args.gram_weight * gram

    model = tf.keras.Model(
        inputs={
            "structured_scales": structured,
            "clinical_text": text,
            "text_present": text_present,
        },
        outputs=risk,
        name="MTCANet",
    )
    model.add_loss(args.contrastive_weight * alignment)
    model.add_metric(hnce, name="h_nce", aggregation="mean")
    model.add_metric(gram, name="gramian", aggregation="mean")
    return model


def focal_loss(alpha, gamma):
    def loss(y_true, y_pred):
        y_true_float = tf.cast(tf.reshape(y_true, (-1, 1)), y_pred.dtype)
        probability = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        positive = -alpha * y_true_float * tf.pow(1.0 - probability, gamma) * tf.math.log(probability)
        negative = -(1.0 - alpha) * (1.0 - y_true_float) * tf.pow(probability, gamma) * tf.math.log(1.0 - probability)
        return tf.reshape(positive + negative, (-1,))

    return loss


def model_inputs(data):
    return {
        "structured_scales": data[0],
        "clinical_text": data[1],
        "text_present": data[2],
    }


def best_mcc_threshold(y_true, scores):
    candidates = np.unique(
        np.concatenate(
            [np.quantile(scores, np.linspace(0.01, 0.99, 991)), np.asarray([0.5])]
        )
    )
    mcc_values = np.asarray(
        [matthews_corrcoef(y_true, scores >= threshold) for threshold in candidates]
    )
    best = np.flatnonzero(mcc_values == mcc_values.max())
    index = best[len(best) // 2]
    return float(candidates[index]), float(mcc_values[index])


def evaluate(y_true, scores, threshold):
    predicted = (scores >= threshold).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "mcc": float(matthews_corrcoef(y_true, predicted)),
        "auroc": float(roc_auc_score(y_true, scores)),
        "auprc": float(average_precision_score(y_true, scores)),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "sensitivity": float(recall_score(y_true, predicted, zero_division=0)),
        "specificity": float(tn / max(tn + fp, 1)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


class DevelopmentMCC(tf.keras.callbacks.Callback):
    def __init__(self, inputs, labels, checkpoint_path, batch_size):
        super().__init__()
        self.inputs = inputs
        self.labels = labels
        self.checkpoint_path = checkpoint_path
        self.batch_size = batch_size
        self.best_mcc = -1.0
        self.best_epoch = 0

    def on_epoch_end(self, epoch, logs=None):
        scores = self.model.predict(
            self.inputs, batch_size=self.batch_size, verbose=0
        ).reshape(-1)
        threshold, mcc = best_mcc_threshold(self.labels, scores)
        print(" - val_mcc: %.4f - val_threshold: %.6f" % (mcc, threshold), flush=True)
        if mcc > self.best_mcc:
            self.best_mcc = mcc
            self.best_epoch = epoch + 1
            self.model.save_weights(self.checkpoint_path)


def save_predictions(path, metadata, labels, scores, threshold):
    with open(path, "w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output, delimiter="\t")
        writer.writerow(
            ["subject_id", "hadm_id", "prediction_time", "reference_time",
             "horizon_hours", "y_true", "y_pred", "probability"]
        )
        for values, label, score in zip(metadata, labels, scores):
            writer.writerow(
                list(values) + [int(label), int(score >= threshold), "%.8g" % score]
            )


def audit_records(records, split, min_hours, max_hours):
    horizons = np.asarray([record["horizon_hours"] for record in records])
    future_rows = sum(
        timestamp > record["prediction_time"]
        for record in records
        for timestamp, _ in record["snapshots"]
    )
    if future_rows:
        raise AssertionError("%s contains %d post-cutoff snapshots" % (split, future_rows))
    if np.any(horizons < min_hours) or np.any(horizons > max_hours):
        raise AssertionError("%s contains an invalid prediction horizon" % split)
    return {
        "count": len(records),
        "positive_rate": float(np.mean([record["label"] for record in records])),
        "min_horizon_hours": float(horizons.min()),
        "max_horizon_hours": float(horizons.max()),
        "post_cutoff_snapshots": int(future_rows),
    }


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    records = {}
    dropped = {}
    audit = {}
    for split in SPLITS:
        records[split], dropped[split] = load_records(
            args.data_dir,
            split,
            args.min_pred_hours,
            args.max_pred_hours,
            args.prediction_time_mode,
        )
        audit[split] = audit_records(
            records[split], split, args.min_pred_hours, args.max_pred_hours
        )
        audit[split]["dropped_without_eligible_prediction_time"] = dropped[split]
        print("%s audit: %s" % (split, audit[split]), flush=True)

    vocabulary = build_vocabulary(records["train"], args.vocab_size)
    text_tables, text_dimensions = load_text_tables(args.data_dir, args.text_features)
    data = {
        split: list(
            vectorize(
                records[split], vocabulary, args.windows, text_tables, text_dimensions
            )
        )
        for split in SPLITS
    }
    standardized = standardize_optional_text(
        data["train"][1], data["devel"][1], data["test"][1], data["train"][2]
    )
    for split, values in zip(SPLITS, standardized):
        data[split][1] = values

    steps_per_epoch = max(int(np.ceil(len(data["train"][3]) / args.batch_size)), 1)
    learning_rate = tf.keras.optimizers.schedules.PolynomialDecay(
        initial_learning_rate=args.learning_rate,
        decay_steps=max(steps_per_epoch * args.epochs, 1),
        end_learning_rate=args.end_learning_rate,
        power=1.0,
    )
    model = build_model(args, len(vocabulary), data["train"][1].shape[1])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0),
        loss=focal_loss(args.focal_alpha, args.focal_gamma),
        metrics=[tf.keras.metrics.AUC(name="auroc", curve="ROC")],
    )
    model.summary()

    checkpoint_path = os.path.join(args.output_dir, "best.weights.h5")
    mcc_callback = DevelopmentMCC(
        model_inputs(data["devel"]), data["devel"][3], checkpoint_path, args.batch_size
    )
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_auroc", mode="max", patience=args.patience
    )
    class_weight = None
    if args.class_weighted:
        train_labels = data["train"][3].astype(np.int32)
        positive = max(int(train_labels.sum()), 1)
        negative = max(int(len(train_labels) - positive), 1)
        total = float(len(train_labels))
        class_weight = {
            0: total / (2.0 * negative),
            1: total / (2.0 * positive),
        }
    model.fit(
        model_inputs(data["train"]),
        data["train"][3],
        validation_data=(model_inputs(data["devel"]), data["devel"][3]),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weight,
        callbacks=[mcc_callback, early_stopping],
        verbose=2,
    )
    model.load_weights(checkpoint_path)

    scores = {
        split: model.predict(
            model_inputs(data[split]), batch_size=args.batch_size, verbose=0
        ).reshape(-1)
        for split in SPLITS
    }
    threshold, _ = best_mcc_threshold(data["devel"][3], scores["devel"])
    results = {
        "protocol": (
            "MTCANet: 1/3/7-day right-aligned UMLS mean pooling; independent Dense "
            "scale encoders; bidirectional hierarchical InfoNCE plus Gramian "
            "alignment; Transformer fusion; focal loss; development-only threshold"
        ),
        "prospective_valid": True,
        "future_data_rule": "Every source timestamp must be <= prediction_time.",
        "prediction_time_mode": args.prediction_time_mode,
        "clinical_text": (
            "disabled pending timestamp-aligned feature generation"
            if not args.text_features
            else "enabled after explicit cutoff-safety acknowledgement"
        ),
        "audit": audit,
        "best_epoch": mcc_callback.best_epoch,
        "model": {
            "windows_days": args.windows,
            "vocab_size": len(vocabulary),
            "d_model": args.d_model,
            "projection_dim": args.projection_dim,
            "num_heads": args.num_heads,
            "num_layers": args.num_layers,
            "dff": args.dff,
            "structured_encoder": args.structured_encoder,
            "structured_top_k": args.structured_top_k,
            "structured_layers": args.structured_layers,
            "adapter_dim": args.adapter_dim,
            "fusion_pooling": args.fusion_pooling,
            "dropout": args.dropout,
            "focal_alpha": args.focal_alpha,
            "focal_gamma": args.focal_gamma,
            "contrastive_weight": args.contrastive_weight,
            "gram_weight": args.gram_weight,
            "temperature": args.temperature,
            "class_weighted": args.class_weighted,
        },
        "train": evaluate(data["train"][3], scores["train"], threshold),
        "devel": evaluate(data["devel"][3], scores["devel"], threshold),
        "test": evaluate(data["test"][3], scores["test"], threshold),
    }
    with open(os.path.join(args.output_dir, "results.json"), "w", encoding="utf-8") as output:
        json.dump(results, output, indent=2, ensure_ascii=False)
    with open(os.path.join(args.output_dir, "cutoff_audit.json"), "w", encoding="utf-8") as output:
        json.dump(audit, output, indent=2, ensure_ascii=False)
    for split in ("devel", "test"):
        save_predictions(
            os.path.join(args.output_dir, split + "_predictions.tsv"),
            data[split][4], data[split][3], scores[split], threshold,
        )
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
