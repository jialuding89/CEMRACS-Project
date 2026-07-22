# CEMRACS Project

A shared repository for the team's data and code, used to store R and Python analysis scripts along with related data files.

## Directory Structure

```
CEMRACS-Project/
├── R/          # R scripts (.R, .Rmd)
├── python/     # Python scripts and notebooks (.py, .ipynb)
├── data/       # Data files (raw and cleaned data)
├── README.md
├── CONTRIBUTING.md
├── LICENSE
└── .gitignore
```

- `R/`: All R scripts and R Markdown documents.
- `python/`: All Python scripts and Jupyter notebooks.
- `data/`: Raw and processed data files. For large files, consider using Git LFS or external storage instead of committing them directly.

## Getting Started

```bash
git clone https://github.com/jialuding89/CEMRACS-Project.git
cd CEMRACS-Project
```

R dependencies should go in `R/renv.lock` (if using renv), and Python dependencies in `python/requirements.txt`.

## Collaboration Guidelines

See [CONTRIBUTING.md](./CONTRIBUTING.md).

## License

This project is licensed under the [MIT License](./LICENSE).
