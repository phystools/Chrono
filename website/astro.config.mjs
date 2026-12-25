import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

export default defineConfig({
  site: 'https://phystools.github.io',
  base: '/ChronoLogic',
  markdown: {
    remarkPlugins: [remarkMath],
    rehypePlugins: [rehypeKatex],
  },
  integrations: [
    starlight({
      title: 'ChronoLogic',
      description: 'Hardware-Roofline Multi-Vendor GPU Physics Simulator, Bare-Metal Compute Core & ChronoBLAS (ChronoLogic Engine v0.2.0) & Embodied-AI SDK (v4.3.0)',
      logo: {
        light: './src/assets/chronologic-lockup-light.svg',
        dark: './src/assets/chronologic-lockup-dark.svg',
        replacesTitle: true,
        alt: 'phystools | ChronoLogic',
      },
      favicon: '/favicon.svg',
      social: [
        { icon: 'github', label: 'GitHub', href: 'https://github.com/phystools/ChronoLogic' },
      ],
      editLink: {
        baseUrl: 'https://github.com/phystools/ChronoLogic/edit/main/website/',
      },
      customCss: ['./src/styles/custom.css'],
      head: [
        { tag: 'link', attrs: { rel: 'preconnect', href: 'https://fonts.googleapis.com' } },
        { tag: 'link', attrs: { rel: 'preconnect', href: 'https://fonts.gstatic.com', crossorigin: '' } },
        {
          tag: 'link',
          attrs: {
            rel: 'stylesheet',
            href: 'https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;700&family=Roboto+Mono:wght@400;500;700&display=swap',
          },
        },
        {
          tag: 'link',
          attrs: {
            rel: 'stylesheet',
            href: 'https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css',
          },
        },
        { tag: 'meta', attrs: { property: 'og:image', content: 'https://phystools.github.io/ChronoLogic/og-image.png' } },
        { tag: 'meta', attrs: { property: 'og:image:width', content: '1200' } },
        { tag: 'meta', attrs: { property: 'og:image:height', content: '630' } },
        { tag: 'meta', attrs: { property: 'og:image:alt', content: 'ChronoLogic v4.3.0 & ChronoLogic Engine v0.2.0 — 136/136 zero-spill kernels, 237 Lean 4 proofs, ChronoBLAS, 7.46x LBVH PBR Render2Sim2Real & 46.48M quadruped steps/s on Blackwell' } },
        { tag: 'meta', attrs: { name: 'twitter:card', content: 'summary_large_image' } },
        { tag: 'meta', attrs: { name: 'twitter:image', content: 'https://phystools.github.io/ChronoLogic/og-image.png' } },
        {
          tag: 'script',
          attrs: { type: 'module', src: '/ChronoLogic/enhance.js' },
        },
      ],
      sidebar: [
        {
          label: 'Start Here',
          collapsed: false,
          items: [
            { label: 'Overview & Quickstart', link: '/' },
            { label: "Beginner's Guide & Tutorial", link: '/guides/beginner/' },
          ],
        },
        {
          label: 'Engineering Guides',
          collapsed: false,
          items: [
            { label: 'Advanced & Porting Guide', link: '/guides/advanced/' },
            { label: 'Accurate Physics, DR & Proofs', link: '/guides/v2-physics-and-verification/' },
            { label: 'V3 Soft Bodies & Cloth', link: '/guides/v3-soft-body-and-cloth/' },
            { label: 'V4 Render2Sim2Real & VLA', link: '/guides/v4-render2sim2real/' },
            { label: 'Architecture Audit & 9-Silicon Roadmap', link: '/guides/architecture-audit/' },
            { label: 'ChronoLogic Studio (GUI & CLI)', link: '/guides/studio/' },
          ],
        },
        {
          label: 'Benchmarks & Reference',
          collapsed: false,
          items: [
            { label: 'Benchmarks & Roofline', link: '/benchmarks/' },
            { label: 'Community Leaderboard', link: '/leaderboard/' },
            { label: 'AI Agents & API', link: '/reference/agent-guide/' },
            { label: 'License (MITNC-1.0)', link: '/license/' },
          ],
        },
        { label: 'ChronoLogic Engine v0.2.0 ↗', link: 'https://github.com/phystools/ChronoLogicEngine' },
        { label: 'phystools Portal ↗', link: 'https://phystools.github.io/' },
      ],
    }),
  ],
});
