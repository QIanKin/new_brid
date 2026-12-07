from mjlab.scripts.train import main

from src.tasks.perching.config.register import register_perching_task


if __name__ == "__main__":
    register_perching_task()
    main()