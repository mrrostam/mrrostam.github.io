# Mohammadreza Rostam's Personal Website

Personal portfolio and blog built with [Hexo](https://hexo.io/) and the [Icarus](https://github.com/ppoffice/hexo-theme-icarus) theme.

🌐 **Live site:** [mrrostam.github.io](https://mrrostam.github.io)

## Quick Start

```bash
# Install dependencies
npm install

# Run local dev server
npm run server

# Build for production
npm run build

# Clean generated files
npm run clean
```

## Project Structure

```
├── source/           # Content files
│   ├── _posts/       # Blog posts
│   ├── projects/     # Project pages
│   ├── courses/      # Course materials
│   ├── teaching/     # Teaching info
│   └── images/       # Static images
├── public/           # Generated site (git-ignored)
├── themes/           # Hexo themes
├── _config.yml       # Main Hexo config
└── _config.icarus.yml # Theme config
```

## Deployment

The site auto-deploys to GitHub Pages via GitHub Actions on push to main. See `.github/workflows/deploy.yml`.

## License

Content © Mohammadreza Rostam. Code under MIT License.
