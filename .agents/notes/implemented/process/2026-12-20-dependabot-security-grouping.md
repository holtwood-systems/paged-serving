# Agent Note: Dependabot 保持 security-only，并按生态合并安全更新

Status: implemented

## Problem

仓库早期曾有 weekly cargo version-updates 配置，后来在 GitHub meta 瘦身
中删除。2026-12-20 复核到仍有 1 个打开的 Dependabot PR：`rustls`
0.23.43→0.23.49。该 PR 尾部没有 npm/pip 安全 PR 常见的 “automated
security fix PRs” 提示，形态更像旧 version-updates 队列的残留；同时，
未来 Rust/GitHub Actions 供应链安全修复仍可能无配置地逐个到达。问题
因此有两层：普通版本追逐必须保持关闭，真正的安全更新则需要按生态合并，
避免逐依赖噪音。

## Decision

新增 `.github/dependabot.yml`：

1. 覆盖现有依赖面：cargo `/` 与 GitHub Actions `/`。
2. `open-pull-requests-limit: 0` 禁用普通 version updates；安全更新不受
   该限制影响，保持 security-only。
3. 每个生态设置 `applies-to: security-updates`、`patterns: ["*"]` 的
   单一分组，让同生态可用安全修复合并为一个分组 PR。
4. `schedule.interval` 采用 monthly；由于 version updates 已禁用，它
   不是噪音来源，只是 Dependabot 配置必填项与将来重访时的低频率默认值。
5. 既有 `rustls` PR 正文缺少 “automated security fix PRs” 提示，不能只凭
   PR 形态归类；以 Dependabot alert 为准。批处理时手工提升到 0.23.49
   后，4 个 rustls alert（2 medium、2 low）全部转为 fixed，因此该 PR
   实际被安全修复 commit 吸收并关闭，而不是按普通版本更新合并。

## Alternatives considered

- **维持无配置现状** — 不增加仓内配置，也不会恢复 weekly version
  updates；但未来安全更新若出现仍会逐依赖开 PR，而且既有 rustls PR 的
  性质继续含糊，否决。
- **直接关闭所有 Dependabot 修复** — PR 噪音最低；但 Rust TLS/HTTP
  依赖是真实网络供应链，关闭安全修复只是把风险移出视野，否决。
- **恢复 monthly grouped version updates** — 依赖会更规律地保持新鲜；
  但本仓是教学/作品集 serving 控制面，先前已经选择降低自动依赖追逐，
  当前问题只需区分安全与版本噪音，否决。
- **手工处理 rustls，不写配置** — 能清掉当前唯一积压；但无法约束未来
  security updates 的开 PR 形态，问题会复发，否决。

## Consequences

- **收益**：普通依赖追逐明确关闭；未来 cargo/GitHub Actions 安全修复
  尽量按生态合并为一个 PR，安全入口与低噪音同时保留。
- **代价**：分组 PR 的 blast radius 比单依赖 PR 大；若分组内一个依赖
  破坏构建，整组需要拆分或逐案处理。
- **已知上限**：`open-pull-requests-limit: 0` 不自动关闭既有 version
  update PR；本次 `rustls` 已由人工安全修复 commit 吸收，但未来若再出现
  配置落地前生成的旧 PR，仍需逐个明确批处理。
- **重访条件**：分组安全 PR 长期红、Rust 安全修复延迟不可接受，或项目
  重新进入活跃维护期时，重访是否恢复 targeted/monthly version updates。

## Verification

- `python3` + PyYAML 可解析 `.github/dependabot.yml`；配置包含 2 个
  update 块，均为 `open-pull-requests-limit: 0` 且含 security-only 分组。
- `npm run verify-notes` 通过。
- 现有 PR 证据：`gh pr view 26 -R holtwood-systems/paged-serving`
  显示 `rustls` 0.23.43→0.23.49，正文无 “automated security fix PRs”
  安全修复提示；这证明 PR 形态不足以判定性质。
- alert 证据：`gh api /repos/holtwood-systems/paged-serving/dependabot/alerts`
  中 4 个 `rustls` alert 在手工更新 0.23.49 推送后均为 `fixed`，fixed_at
  均为 2026-12-20T13:26:16Z，严重度为 2 medium、2 low。
