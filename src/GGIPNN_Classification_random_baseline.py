"""Random gene embedding baseline using the same GGIPNN and leakage-aware splits.
Run with Python and TensorFlow 2.x compatibility API (tested for syntax, not full training).
"""
import argparse
import csv
import json
import os
import random
from collections import defaultdict

import numpy as np
import torch
import tensorflow.compat.v1 as tf
from sklearn import metrics
import GGIPNN

tf.disable_v2_behavior()


def load_split(folder, name):
    prefix = {'train': 'train', 'valid': 'valid', 'test': 'test'}[name]
    with open(os.path.join(folder, prefix + '_text.txt'), encoding='utf-8') as f:
        pairs = [line.strip().split() for line in f if line.strip()]
    with open(os.path.join(folder, prefix + '_label.txt'), encoding='utf-8') as f:
        labels = [int(line.strip()) for line in f if line.strip()]
    if len(pairs) != len(labels) or any(len(p) != 2 for p in pairs) or any(y not in (0, 1) for y in labels):
        raise ValueError('Invalid split: ' + name)
    return pairs, np.asarray(labels, dtype=np.int32)


def canonical(pair):
    return tuple(sorted(pair))


def remove_conflicting_train(pairs, labels):
    by_pair = defaultdict(set)
    for p, y in zip(pairs, labels):
        by_pair[canonical(p)].add(int(y))
    conflicts = {p for p, ys in by_pair.items() if len(ys) > 1}
    keep = [i for i, p in enumerate(pairs) if canonical(p) not in conflicts]
    return [pairs[i] for i in keep], labels[keep], len(conflicts), len(pairs)-len(keep)


def scores_and_metrics(sess, model, x, y, batch_size):
    probs = []
    for i in range(0, len(x), batch_size):
        probs.append(sess.run(model.softmax_scores, feed_dict={model.input_x: x[i:i+batch_size], model.dropout_keep_prob: 1.0}))
    probs = np.concatenate(probs, axis=0)[:, 1]
    pred = (probs >= 0.5).astype(int)
    result = {
        'auroc': float(metrics.roc_auc_score(y, probs)) if len(set(y)) == 2 else None,
        'auprc': float(metrics.average_precision_score(y, probs)),
        'accuracy': float(metrics.accuracy_score(y, pred)),
        'precision': float(metrics.precision_score(y, pred, zero_division=0)),
        'recall': float(metrics.recall_score(y, pred, zero_division=0)),
        'f1': float(metrics.f1_score(y, pred, zero_division=0)),
        'positive_fraction': float(np.mean(y)),
        'n': int(len(y)),
    }
    return probs, result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--embedding-pt', required=True)
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--learning-rate', type=float, default=1e-3)
    ap.add_argument('--dropout-keep-prob', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.set_random_seed(args.seed)

    splits = {s: load_split(args.data_dir, s) for s in ('train', 'valid', 'test')}
    pairs, labels = splits['train']
    pairs, labels, n_conflicts, n_removed = remove_conflicting_train(pairs, labels)
    splits['train'] = pairs, labels
    sets = {s: {canonical(p) for p in splits[s][0]} for s in splits}
    overlaps = {f'{a}_{b}': len(sets[a] & sets[b]) for a,b in [('train','valid'),('train','test'),('valid','test')]}
    if any(overlaps.values()):
        raise ValueError('Interaction overlap between downstream splits: ' + str(overlaps))

    embeddings = torch.load(args.embedding_pt, map_location='cpu', weights_only=False)
    if not isinstance(embeddings, dict):
        raise TypeError('Expected gene-to-vector dictionary in .pt file')
    names = sorted(embeddings)
    vectors = np.stack([np.asarray(embeddings[g], dtype=np.float32).reshape(-1) for g in names])
    if vectors.shape[1] != 200 or not np.isfinite(vectors).all():
        raise ValueError('Expected finite 200-dimensional gene vectors')
    # Random baseline: preserve per-gene vector norms but randomize all directions.
    # This keeps the input dimensionality and magnitude comparable to CLIP.
    clip_norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    rng = np.random.RandomState(args.seed)
    random_vectors = rng.standard_normal(vectors.shape).astype(np.float32)
    random_vectors /= np.maximum(np.linalg.norm(random_vectors, axis=1, keepdims=True), 1e-12)
    vectors = random_vectors * clip_norms
    gene_to_id = {g: i for i,g in enumerate(names)}
    used_genes = {g for s in splits for pair in splits[s][0] for g in pair}
    missing = sorted(used_genes - set(gene_to_id))
    if missing:
        raise ValueError(f'Missing embeddings for {len(missing)} genes; examples: {missing[:10]}')
    x = {s: np.asarray([[gene_to_id[g] for g in pair] for pair in splits[s][0]], dtype=np.int32) for s in splits}
    y = {s: splits[s][1] for s in splits}
    audit = {'baseline': 'random_direction_norm_matched', 'seed': args.seed, 'embedding_count': len(names), 'embedding_dim': vectors.shape[1],
             'train_conflicting_unique_pairs': n_conflicts, 'train_rows_removed_for_conflicts': n_removed,
             'split_overlaps': overlaps, 'missing_genes': len(missing),
             'split_counts': {s: {'total': len(y[s]), 'positive': int(y[s].sum())} for s in splits}}
    print('AUDIT:', json.dumps(audit, indent=2), flush=True)
    with open(os.path.join(args.output_dir, 'audit.json'), 'w') as f:
        json.dump(audit, f, indent=2)

    graph = tf.Graph()
    with graph.as_default():
        tf.set_random_seed(args.seed)
        model = GGIPNN.GGIPNN(sequence_length=2, num_classes=2, vocab_size=len(names),
                              embedding_size=200, hidden_dimension=100, embedTrain=False, l2_lambda=0.0)
        optimizer = tf.train.AdamOptimizer(args.learning_rate)
        train_op = optimizer.minimize(model.loss)
        saver = tf.train.Saver(max_to_keep=1)
        init = tf.global_variables_initializer()
        checkpoint = os.path.join(args.output_dir, 'best_ggipnn')
        with tf.Session(graph=graph, config=tf.ConfigProto(allow_soft_placement=True)) as sess:
            sess.run(init)
            sess.run(model.W.assign(vectors))
            best_ap = -float('inf')
            history = []
            for epoch in range(1, args.epochs+1):
                indices = np.random.permutation(len(y['train']))
                losses = []
                for i in range(0, len(indices), args.batch_size):
                    b = indices[i:i+args.batch_size]
                    yy = np.eye(2, dtype=np.float32)[y['train'][b]]
                    _, loss = sess.run([train_op, model.loss], feed_dict={
                        model.input_x: x['train'][b], model.input_y: yy,
                        model.dropout_keep_prob: args.dropout_keep_prob})
                    losses.append(float(loss))
                _, val = scores_and_metrics(sess, model, x['valid'], y['valid'], args.batch_size)
                entry = {'epoch': epoch, 'train_loss': float(np.mean(losses)), **{'valid_'+k:v for k,v in val.items()}}
                history.append(entry)
                print(f"Epoch {epoch}/{args.epochs} | loss={entry['train_loss']:.5f} | valid_AUPRC={val['auprc']:.5f} | valid_AUROC={val['auroc']:.5f}", flush=True)
                if val['auprc'] > best_ap:
                    best_ap = val['auprc']
                    saver.save(sess, checkpoint)
                    best_epoch = epoch
            with open(os.path.join(args.output_dir, 'history.json'), 'w') as f:
                json.dump(history, f, indent=2)
            saver.restore(sess, checkpoint)
            test_probs, test_result = scores_and_metrics(sess, model, x['test'], y['test'], args.batch_size)
            val_probs, val_result = scores_and_metrics(sess, model, x['valid'], y['valid'], args.batch_size)
            results = {'baseline': 'random_direction_norm_matched', 'best_epoch': best_epoch, 'validation': val_result, 'test': test_result}
            with open(os.path.join(args.output_dir, 'results.json'), 'w') as f:
                json.dump(results, f, indent=2)
            with open(os.path.join(args.output_dir, 'test_predictions.csv'), 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['gene_1','gene_2','true_label','predicted_probability'])
                for pair, label, prob in zip(splits['test'][0], y['test'], test_probs):
                    w.writerow([pair[0], pair[1], int(label), float(prob)])
            print('FINAL RESULTS:', json.dumps(results, indent=2), flush=True)

if __name__ == '__main__':
    main()
