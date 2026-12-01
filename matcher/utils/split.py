def train_test_split_by_entity(in_path, train_path, test_path, train_frac=0.8):
    """Split name-pair tsv into train/test by unique query name"""

    if not 0 < train_frac < 1:
        raise ValueError(f"train_frac must be between 0 and 1, got {train_frac}")
    
    # Unique names
    names = {}
    with open(in_path, encoding='utf-8') as fp:
        for line in fp:
            names.setdefault(line.split('\t', 1)[0], None)
    names = list(names)

    n_train = int(len(names) * train_frac)
    train_names = set(names[:n_train])

    # Copy each line to train or test split
    n_train_rows = n_test_rows = 0
    with open(in_path, encoding='utf-8') as fp, \
         open(train_path, 'w', encoding='utf-8') as train_fp, \
         open(test_path, 'w', encoding='utf-8') as test_fp:
        for line in fp:
            if line.split('\t', 1)[0] in train_names:
                train_fp.write(line)
                n_train_rows += 1
            else:
                test_fp.write(line)
                n_test_rows += 1

    return n_train_rows, n_test_rows
