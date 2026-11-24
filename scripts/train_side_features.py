#!/usr/bin/env python3
"""Entry: Model2Vec plain embeddings + structured side features (source_id).

Train + test eval:
  python scripts/train_side_features.py

Predict:
  python scripts/train_side_features.py --predict "Syria: Flash Appeal" \\
      --has-file --pagecount 18 --source-id 1503

Requires manifest columns date_created/source_id (via --enrich-manifest or
resample from a refreshed catalog) and plain embeddings under data/embeddings/.
"""

from rw_title_classifier.side_features import main

if __name__ == "__main__":
    main()
