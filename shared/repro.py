"""Helpers that make the notebooks run from a fresh clone (Colab or local)."""
import os
import pandas as pd

# The five held-out test districts (one per Seoul planning region), fixed in 03_merge_split_C.
TEST_GU = ['용산구', '성북구', '서대문구', '금천구', '강동구']


def ensure_test_file(data_dir, test_path):
    """Rebuild test_LOCKED_v2.csv (151 sensors) from labels_v2.csv + features_v2.csv if it is missing.

    During the project the test file was kept outside the shared folder so nobody could look at it
    before the single final scoring (2026-12-11). The same rows are the TEST_GU districts of
    labels_v2 + features_v2, so after scoring they can be rebuilt exactly, in train_v2's column order.
    """
    if os.path.exists(test_path):
        return test_path
    lab_p, feat_p = os.path.join(data_dir, 'labels_v2.csv'), os.path.join(data_dir, 'features_v2.csv')
    if not (os.path.exists(lab_p) and os.path.exists(feat_p)):
        return test_path
    lab, feat = pd.read_csv(lab_p), pd.read_csv(feat_p)
    test = lab.merge(feat.drop(columns=['gu', 'lat', 'lon']), on='sensor_id')
    test = test[test['gu'].isin(TEST_GU)].reset_index(drop=True)
    test.to_csv(test_path, index=False)
    print(f'test file rebuilt from labels_v2 + features_v2: {len(test)} sensors -> {test_path}')
    return test_path
