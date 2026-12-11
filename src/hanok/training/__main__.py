"""Compatibility import for scripts that used the original filename."""
from .trainer import main, parse_args


if __name__ == '__main__':
    main(parse_args())
