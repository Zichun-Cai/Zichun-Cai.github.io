---
# Leave the homepage title empty to use the site title
title: ''
summary: ''
date: 2022-10-24
type: landing

sections:
  - block: resume-biography-3
    content:
      # Choose a user profile to display (a folder name within `content/authors/`)
      username: me
      text: ''
      # Show a call-to-action button under your biography? (optional)
      button:
        text: 下载简历 (CV)
        url: uploads/resume.pdf
      headings:
        about: '个人简介'
        education: '教育经历'
        interests: '研究方向'
    design:
      # Use the new Gradient Mesh which automatically adapts to the selected theme colors
      background:
        gradient_mesh:
          enable: true

      # Name heading sizing to accommodate long or short names
      name:
        size: md # Options: xs, sm, md, lg (default), xl

      # Avatar customization
      avatar:
        size: medium # Options: small (150px), medium (200px, default), large (320px), xl (400px), xxl (500px)
        shape: circle # Options: circle (default), square, rounded
  - block: markdown
    content:
      title: '📚 我的研究'
      subtitle: ''
      text: |-
        我是香港城市大学计算机科学在读博士生，主要研究方向为 AI 基础设施（AI Infra）、分布式系统与 AI Agent。

        我的研究聚焦于构建高效可扩展的 AI 系统基础设施、分布式协议以及面向 DeFi 场景的自主智能体。

        欢迎随时联系交流与合作 😃
    design:
      columns: '1'
  - block: collection
    id: papers
    content:
      title: 发表论文
      filters:
        folders:
          - publications
        featured_only: true
    design:
      view: article-grid
      fill_image: false
      columns: 2
      show_date: false
      show_read_time: false
      show_read_more: false
  - block: collection
    content:
      title: 近期论文
      text: ''
      filters:
        folders:
          - publications
        exclude_featured: false
    design:
      view: citation
  - block: collection
    id: blog
    content:
      title: 技术博客
      subtitle: ''
      text: ''
      page_type: blog
      count: 10
      filters:
        author: ''
        category: ''
        tag: ''
        exclude_featured: false
        exclude_future: false
        exclude_past: false
        publication_type: ''
      offset: 0
      order: desc
    design:
      view: card
      spacing:
        padding: [0, 0, 0, 0]
---
