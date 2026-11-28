"""Compatibility entry point for LIBERO-Plus camera evaluation."""
import logging
from eval_libero import main

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
