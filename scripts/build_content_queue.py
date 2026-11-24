#!/usr/bin/env python3
"""Build stratified data/content_queue.csv (default 3k/class, last 10y)."""

from rw_content_classifier.queue import main

if __name__ == "__main__":
    main()
