"""Produce the CoMove association diagrams with the original comove/run.py selection."""

from figure_setup import parser, prepare


def main():
    cli = parser(__doc__)

    args = cli.parse_args()
    out = prepare(args.output_dir)
    import os

    os.chdir(out)
    import Comove

    Comove.findfriends(
        "TOI-5671",
        -1.75,
        velocity_limit=5.0,
        search_radius=25.0,
        radec=["14:04:02.21", "38:37:05.99"],
        output_directory=None,
        verbose=False,
        showplots=False,
    )


if __name__ == "__main__":
    main()
