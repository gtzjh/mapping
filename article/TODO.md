# Main 与 SI 顺序修改清单

更新日期：2026-11-26。

本清单已将原 35 条讨论记录整理为 25 个可执行 TODO。相关修改合并为同一交付项，旧编号对应关系见末尾。所有已确认决定继续有效。当前 T01–T24 已完成修改并通过独立验收；T25 待执行。

## 1. 执行范围与顺序

- 按 T01 → T25 严格串行执行。当前项通过验收并提交 commit 后，才启动下一项；不得并行研究、写作或验收不同 TODO。
- 每项由 subagent 执行，另一个未参与该项执行的 subagent 独立验收；调度 agent 负责分工、亲自审阅、维护本清单和 Git 提交。
- 涉及正文写作时，遵循 `article/AGENTS.md`：三轮写作依次交给三个新建的 `gpt-6-astra`、`low` subagent；每轮由调度 agent 审阅后再派下一轮。纯标题、层级、删除与迁移任务按明确范围执行，不借此扩写整篇正文。
- 每项的研究、三轮写作（适用时）、独立验收和修正均在该项内部串行完成。subagent 不自行提交，不操作其他 TODO。
- 每项只提交一次：最终改动、必要的 `bib.bib` 更新和本清单的完成记录一起提交。失败项不勾选、不提交、不进入下一项。
- 本清单中的文件路径均相对当前执行 worktree。主工作区由 `git worktree list --porcelain` 的第一个 worktree 确定，执行根目录由 `git rev-parse --show-toplevel` 确定。
- 正文和注释语言沿用现稿：中文正文与英文标题；不将整理任务扩大为全文英译。目标期刊以稿件现有注释为准，目前为 Remote Sensing of Environment。

### Git 启动与隔离

1. 在主工作区的 `main` 上检查状态，提交本轮任务的基线材料，再创建修改分支。只暂存已核实属于本任务的文件，其他工作原样保留。
2. 整理时的状态：HEAD 为 `53ba986`，`main.tex`、`si.tex`、`bib.bib` 已在提交中；新增未跟踪文件为本清单和用户提供的参考文献 Markdown。执行时重新检查，以实际状态为准，不为已提交的正文制造空提交。
3. 确保主工作区 `.gitignore` 中有独立一行 `/.worktree/`；当前已存在。
4. 从基线提交创建 `codex/article-todo-revision`，配套 worktree 放在主工作区的 `.worktree/article-todo-revision/`。如已存在，先核实归属和状态后续接或使用不冲突的新名称，不覆盖已有工作。
5. 所有修改均在新 worktree 中完成。基线保存后，主工作区 `main` 不再承接修订；不自动合并、不 push、不创建 PR。
6. commit 使用中文摘要和分点正文。摘要带 TODO 编号；正文各点写明修改对象和具体变更，并简述验收。

### 文件与验收约定

- 每项默认修改 `article/TODO.md` 以记录完成状态；下文“文件”列出额外允许改动的文件。未列出的文件默认只读。
- 允许按新增引文需要修改 `article/bib.bib`。原始参考文献 Markdown 保持只读。不修改任何 AGENTS 文档，不改业务代码，不新增测试或运行实验。
- 每项验收包括：对照本项全部要求审阅 diff；核查标题层级与空行、单自然段单源码行、学名斜体、公式与文字衔接、引文键存在性、交叉引用去向，以及事实依据。
- 新增引文有 DOI 时通过 Crossref 核查；无 DOI 或查询不到时核对原始发布机构或出版方。将核查来源简记在本清单对应项的执行记录中，不另建大量报告。
- 空间划分支持文献必须使用 `journal-filter` 技能筛选并符合清单。集成学习与蒸馏允许引用 arXiv 预印本和会议论文，有正式版本时优先引用正式版本。这一例外不扩展到所有文献。
- `.tex` 不编译。执行 `git diff --check` 并人工检查相关源码；提交钩子正常运行，不跳过或抑制。
- 每次改名、删除或迁移，同步处理本项直接导致失效的 Main/SI 引用；可对另一份 `.tex` 作必要的引用修正，不借机提前实施其他 TODO。`SI Text Sx` 是用户允许的占位格式，应能说明对应的实际内容，不能让占位符掩盖被删除的目的地。
- 不凭代码实现或设计方案宣称训练、评价、制图已经完成。资料不足的数值、指标、结果和经验性结论保留规范中文 `% TODO：……`；既有禁止保存的实现信息直接删除，不转存为待补项。
- 验收可以确认“结构/表达修改完成，研究事实仍待补充”，但必须逐项写明残留信息缺口，不能将其宣称为研究结果已完成。
- 每项完成时在该项下追加“执行记录”：修改摘要、实际证据与引文核查来源（如适用）、独立验收结论、残留缺口，并更新文首和末尾的当前进度。提交摘要带 T 编号作为追踪依据，不在提交自身的文件中预填其 commit hash。

## 2. 已收到的参考材料

用户提供：`article/references/MinerU_markdown_s41597-024-03686-2_2125909909081010176.md`。

- 标题：European pollen reanalysis, 1980–2022, for alder, birch, and olive；作者署名为 Mikhail Sofiev et al.；DOI 线索为 `10.1038/s41597-024-03686-2`，正式书目信息在新增引文前核查。
- 已读取摘要、Background & Summary、研究目标及分布图来源相关内容。整体时间跨度为 1980–2022 年，共 43 年；其中 Alnus、Betula 为 1980–2022 年，Olea 为 1985–2022 年。先前“约 20 年”的口述已由原文纠正。
- T01 优先参考其中欧洲花粉研究需求、跨区域研究价值及植物分布资料不足的背景。该材料是花粉再分析研究，不是我们自己的植物分布数据或结果证据。
- 文献涉及 Alnus、Betula、Olea，不能单独证明我们四个目标属 Fagus、Populus、Alnus、Betula 全部具有同样的代表性。需要时核查其他已有来源；不把 Olea 改成我们的研究对象。
- MinerU 文本存在 OCR、公式和断词噪声。关键事实对照上下文，正式引用核对出版方；不直接复制其参考文献为已核实来源。

## 3. Main：方法部分

### T01 — Study Area（原 1、2、3）

- [x] 完成并验收。
- **问题：**研究区介绍混入经纬度限制和年度覆盖规则，目标植物介绍逐城罗列；选择欧洲作为大尺度案例的理由不集中。
- **处理：**改名为 `Study Area`；删除该小节现有 TODO、训练观测经纬度范围句和年度制图范围句。结合已提供论文说明欧洲大陆案例的研究价值。保留四个目标属，以既有研究支持其代表性和典型性，取消逐城市案例与逐城引文；不把来源论文的花粉再分析范围套入本研究。
- **文件：**`article/main.tex`；必要时 `article/bib.bib`。
- **验收：**标题与删除项符合要求；背景论述有来源；四属及研究对象不变；不再等待用户提供已收到的论文；若引用新文献，书目信息已核查。

- **执行记录：**完成三轮指定模型写作与调度审阅；改名并精简 Study Area，删除原 TODO、经纬度及年度覆盖规则，保留研究时段、分辨率、四属和背景类；新增 Sofiev 等欧洲花粉再分析引文。书目信息经 [Crossref](https://api.crossref.org/works/10.1038/s41597-024-03686-2) 核对，并对照[出版方](https://www.nature.com/articles/s41597-024-03686-2)和用户提供原文；整体跨度为 1980–2022 年共 43 年，Olea 的研究目标覆盖为 1985–2022 年。四属依据同时核对 [Aerts 作者公开稿表2](https://sciensano.be/sites/default/files/aerts_et_al_2021_lurp_pollenpark.pdf)。独立验收要求将分布资料缺口限定于原论文涉及的树木类群，第三轮执行者定点修正后复核通过；格式、引文及 `git diff --check` 通过。最终边界、类别组成与制图执行状态仍待研究材料核实，本项不代表相关研究已完成。

### T02 — 数据来源标题与 Auxiliary Data 分段（原 4）

- [x] 完成并验收。
- **问题：**标题不统一，辅助数据来源混在同一段。
- **处理：**改为 `Data Sources and Preprocessing`；卫星嵌入小标题改为 `Google Satellite Embedding`；保留 `Auxiliary Data`，每种辅助数据来源独立一个自然段，特别区分土地覆盖与生态区资料。
- **文件：**`article/main.tex`。
- **验收：**两个改名准确；各辅助来源分段明确；不改变来源、覆盖或用途等事实。

- **执行记录：**统一数据来源、卫星嵌入和辅助数据标题，将 WCVP、GIFT、土地覆盖及生态区分别成段，仅调整分段与必要标点。额度保护中断恢复后，独立验收确认来源、覆盖、用途、注释和引用均保留，未提前处理 T03；源码审阅及 `git diff --check` 通过。未新增引文。辅助资料获取处理状态、生态区来源及边界一致性仍待核实，原 TODO 保留。

### T03 — Data Integration and Processing（原 5、6）

- [x] 完成并验收。
- **问题：**样本整合与空间划分分散，正文质量控制偏细，空间划分动机不足。
- **处理：**合并 Sample preparation and integration 与 Spatial partitioning and validation design，置于 Data Sources and Preprocessing 下，作为 `subsubsection{Data Integration and Processing}`。质量控制用一句话概括，以 `SI Text Sx` 指向 SI。空间策略沿用现稿，重点补充降低空间依赖影响的理由；安排检索 subagent 使用 `journal-filter` 筛选证据，不将空间划分描述为保证完全消除空间自相关。
- **文件：**`article/main.tex`；必要时 `article/bib.bib`。
- **验收：**合并后只有一个对应小节，层级正确；网格、缓冲、测试留出及教师/学生分折含义保留；新增动机与实际设计一致，文献符合筛选要求。

- **执行记录：**经三轮指定模型写作和调度审阅，合并样本整合与空间划分为指定 subsubsection，质量控制压缩为一句并说明 SI Text Sx 去向，保留全部空间参数与折分工，同步评价段旧标题引用。journal-filter 硬白名单接受既有 Karasiak 等文献（Remote Sensing，ISSN 2072-4292；26 种期刊中该刊接受 1 篇，其余均 0；无未确认归属），定向核查[出版方全文](https://www.mdpi.com/2072-4292/11/21/2512)第3.3及4.1节；[Crossref 查询](https://api.crossref.org/works/10.3390/rs11212512)尝试返回工具错误，书目信息通过出版方核对，未新增书目。不宣称广泛检索或本项目参数充分消除空间依赖。独立验收确认范围、事实、引用及格式通过，`git diff --check` 通过。筛选和划分执行情况、样本量、类别及各子集支持量仍待核实。

### T04 — Main 模型训练与蒸馏（原 7、8）

- [x] 完成并验收。
- **问题：**方法细节分散，集成与蒸馏的采用理由不突出。
- **处理：**改名为 `Model Training and Distillation`，正文恰为两个自然段：第一段讲集成减轻单模型预测偏差、提升稳健性的动机；第二段讲降低集成体量和推理开销、实现快速推理的蒸馏动机。类似研究的使用情况一句话概括，以两至三篇典型文献支持，不逐篇介绍案例。允许 arXiv/会议论文，优先正式版本。
- **文件：**`article/main.tex`；必要时 `article/bib.bib`。
- **验收：**两段结构明确；方法动机与实测改善区分；未虚构精度或加速结果；Main 仍保留训练与蒸馏的合并标题，不能误套 SI 的拆分要求。

- **执行记录：**三轮指定模型重写并经调度审阅，将 Main 模型部分改为指定标题和两个自然段，保留候选、袋装、加权集成、教师选择与学生验证关系，突出采用动机并同步旧标题指引。复用两条既有引用，核对 [Caruana 作者原文](https://www.cs.cornell.edu/~alexn/papers/shotgun.icml04.revised.rev2.pdf)与 [Hinton 原始发布页](https://arxiv.org/abs/1503.02531)及全文；Crossref 本次尝试访问失败，未记作成功、未新增书目。独立验收确认两段、事实边界、引用与格式通过，`git diff --check` 通过。训练、选择、教师处理与蒸馏状态、最终类别及选择用宏平均 F1 汇总仍待核实。

### T05 — Main 评价与置信度整合（原 9、10）

- [x] 完成并验收。
- **问题：**年度制图和置信度独立成节，评价部分过度分层。
- **处理：**将 Prediction Confidence 内容/待定事项移入 `Accuracy Assessment and Comparison` 后，删除 Annual mapping and prediction confidence 整个独立小节及年度制图独立叙述。评价部分围绕模型评估和不确定性组织，不再设三个原下级标题。将原精度评价、分布产品比较、模型性能与推理效率比较的相关内容合并为自然段；保留 Main 的产品比较和效率讨论，不因 SI 删除而一并删掉。
- **文件：**`article/main.tex`。
- **验收：**旧年度小节及三个下级标题消失；置信度事项有承接；产品比较仍在 Main；未擅自选择尚未确定的置信度指标或编造分析结果。

- **执行记录：**执行 agent 完成标题、删除和内容迁移，保留评价各自然段，将置信度及评价 TODO 集中到评价标题下，修正直接失效的标题指引和方法结构注释。调度审阅及独立验收确认 Main 产品比较、模型比较与效率内容完整，无提前修改 SI；`git diff --check` 通过。无新增引文。置信度定义、评价结果、参考产品与比较协议、模型清单和资源测量仍待核实。

## 4. Main：Results 与 Discussion

### T06 — Results 压缩标题层级（原 11）

- [x] 完成并验收。
- **问题：**Results 使用 section/subsection/subsubsection 三层，结构冗长。
- **处理：**保留现有 section 与 subsection，取消全部 subsubsection，将对应内容和有用写作注释归入父级，以自然段组织。
- **文件：**`article/main.tex`。
- **验收：**Results 范围没有 subsubsection；各原主题均有去向；当前大量内容只是写作注释，不将它们改成未经证实的结果。

- **执行记录：**删除 Results 内 9 个三级标题，保留 5 个父级小节并逐字归并原写作注释。调度审阅与独立验收确认主题完整、无越界和失效标题指引，标题空行与 `git diff --check` 通过。未新增引用或结果正文。地图、评价数值、产品与模型比较、置信度结果仍待研究材料补充。

### T07 — Discussion 数据集价值（原 12、13、16 的第一部分）

- [x] 完成并验收。
- **问题：**第一部分标题平铺直述，数据集的大尺度精细信息价值不突出。
- **处理：**改为 `Fine spatial detail for continental pollen source assessment`，围绕大尺度覆盖与高空间分辨率对花粉排放清单和资源管理的价值组织现有内容及写作注释。有证据时补足论述；缺少产品结果时保留具体待补项。
- **文件：**`article/main.tex`；必要时 `article/bib.bib`。
- **验收：**标题与已确认措辞完全一致；论述聚焦数据用途，未虚构已实现的管理效果或产品优势。

- **执行记录：**按指定措辞改名，整理第一讨论小节写作注释，将大陆覆盖、高分辨率、属级与年度信息联系到花粉清单和资源管理用途。现无产品结果，新增具体中文 TODO 而未生成讨论正文或新增引用。调度与独立验收确认范围、标题、主题和格式通过，`git diff --check` 通过。实际覆盖、精细图例、产品比较与应用证据仍待补充。

### T08 — Discussion 方法框架价值（原 12、14、16 的第二部分）

- [x] 完成并验收。
- **问题：**公民科学与集成模型分开讨论，未统合数据和方法的共同价值。
- **处理：**将原第二、第三部分合并为 `Integrating complementary data for scalable plant mapping`。依次讨论 GBIF 公民科学潜力、Google Satellite Embedding 多模态表征与信息整合、集成深度学习和蒸馏的结合；最后一项篇幅简短。将相关挑战和局限迁入现有最后一节，避免迁移过程中丢失。此步后 Discussion 共三个 subsection，无更细标题。
- **文件：**`article/main.tex`；必要时 `article/bib.bib`。
- **验收：**三个主题均有安排；第二部分集中讨论价值；已迁移局限可定位；不凭空宣称模型优于对照。

- **执行记录：**合并第二、第三讨论小节，按 GBIF、卫星嵌入、集成与蒸馏顺序整理注释，将公民科学挑战与模型适用条件移至末节。调度及独立验收确认三个主题完整、三小节结构准确、无优势预设和越界，`git diff --check` 通过。未新增正文和引用。样本来源覆盖、表征分析、模型分类与效率对照证据仍待补充，已列 TODO。

### T09 — Limitations and Outlook（原 15、16 的最后部分）

- [x] 完成并验收。
- **问题：**局限讨论与方法价值可能重复，展望标题需统一。
- **处理：**最后一部分改为 `Limitations and Outlook`。整合 T08 迁入的公民科学局限与原有局限，结合实际证据说明偏差、覆盖等问题及其影响，并给出对应展望；示例不是已验证结论。
- **文件：**`article/main.tex`。
- **验收：**Discussion 最终恰为三个已确认标题；局限集中且不重复；缺失证据以规范 TODO 标明。

- **执行记录：**末节改为指定标题，合并公民科学与原有局限注释，要求限制、影响和展望逐项对应，并明确建议与验证结论的区别。调度及独立验收确认三个标题、局限归属与格式通过，`git diff --check` 通过。未新增正文或引文。标签像元误差、样本组成、清洗效果、有效覆盖及分属分区年度评价证据仍待补充，已列具体 TODO。

## 5. SI：数据与划分

### T10 — 数据收集与处理层级（原 17）

- [x] 完成并验收。
- **问题：**Supporting Information 下的数据收集 section 层级不合要求。
- **处理：**Data Collecting and Processing 降为 subsection；其下当前数据/处理小节降为 subsubsection，下面不再细分。包括暂未要求改写的 Training sample integration and final selection，仅调整其所属层级，保留内容。
- **文件：**`article/si.tex`。
- **验收：**层级符合已确认 A 方案；内容与注释保留；不把 Data Partitioning 也加上下级标题。

- **执行记录：**数据收集标题及其五个子节各降一级，保留训练样本小节，正文和注释逐字不变。调度及独立验收确认层级、范围、引用和标题空行通过，`git diff --check` 通过。无新增引文；数据获取处理状态和各阶段样本量等原有缺口保留。

### T11 — GBIF 数据小节（原 18）

- [x] 完成并验收。
- **问题：**Observation data acquisition and preliminary screening 使用流程式长标题。
- **处理：**直接以 `GBIF` 为标题，按数据来源、获取和初筛组织现有内容；不扩大数据获取范围或改变筛选条件。
- **文件：**`article/si.tex`。
- **验收：**标题直接对应数据名称；事实和现有不确定项保留；没有新增未经核实的获取完成状态。

- **执行记录：**仅将 SI 观测小节标题改为 GBIF；现有两段已按来源获取与初筛组织，保持全部正文和 TODO。调度及独立验收确认无范围扩大、完成状态新增或失效引用，`git diff --check` 通过。未新增文献；实际快照、获取日期、逐年覆盖与来源组成仍待核实。

### T12 — 拆分学名校准与生活型确认（原 19）

- [x] 完成并验收。
- **问题：**分类名称处理与生活型确认混在一起。
- **处理：**拆成 `Taxonomic Standardization` 与 `Life Form Classification` 两个 subsubsection：前者讲 WCVP 学名校准，后者讲 GIFT 对生活型的补充确认。必要时只读核查实际处理，准确保留 WCVP 也提供生活型信息的事实，不虚构数据库分工。
- **文件：**`article/si.tex`；新增正式引用时可改 `article/bib.bib`。
- **验收：**两个目的各自成节；数据库实际用途准确；不改变最终乔木筛选与研究分类层级。

- **执行记录：**拆分两个指定标题，将原有名称依据与 GBIF 匹配、WCVP/GIFT 生活型内容分别归位。研究与独立验收只读核对 `datapreparation/step1_1_classify_wcvp_lifeforms.py`、`step1_2_fill_lifeforms_from_gift.R`、`step1_3_match_gbif_species_keys.py`、`step1_4_build_candidate_species.py` 及训练筛选设置，确认数据库分工、三类归并及最终乔木条件。原脚注迁移，无新增引文。调度和独立验收通过，`git diff --check` 通过；快照、匹配日期、完成状态、候选及生活型组成仍待核实。

### T13 — Data Cleaning（原 20）

- [x] 完成并验收。
- **问题：**清洗描述笼统，未简洁列明实际项目。
- **处理：**安排研究 subagent 只读定位实际 R 包与调用，再核查该包官方文档。改名为 `Data Cleaning`，用普通正文 `1)`、`2)` 等简洁列出实际启用的检查，比 Main 稍详细；不列包的所有功能，不堆砌实现参数。
- **文件：**`article/si.tex`；必要时 `article/bib.bib`。R/Python 代码只读。
- **验收：**各清洗条目都有实际调用与官方含义依据；区分配置意图和已执行证据；不能确认的执行状态保留 TODO；不改代码、不运行数据处理。

- **执行记录：**研究只读核对 `datapreparation/step4_clean.R` 及 `step4/coordinate_checks.R`、`dataset_checks.R`、`format.R`，并对照 [CoordinateCleaner 官方函数文档](https://ropensci.github.io/CoordinateCleaner/reference/index.html)与[热点检查文档](https://docs.ropensci.org/CoordinateCleaner/reference/cc_aohi.html)。三轮指定模型将 Data Cleaning 写为六项实际检查，纠正精确重复、地理质心和来源组整体剔除表述，限定未定记录保留的环节。调度与独立验收确认事实、范围及格式通过，`git diff --check` 通过；无新增引文、未运行清洗。参考清单和边界来源、年度执行、保留剔除量及缓冲单位作用范围仍待核实。

### T14 — Spatial Thinning of Occurrence Data（原 21）

- [x] 完成并验收。
- **问题：**标题混合去重与稀疏化，需要核实方法表述。
- **处理：**改名为 `Spatial Thinning of Occurrence Data`；研究 subagent 阅读当前引用的稀疏化论文（现稿为 spThin 论文）并只读对照实现，核实按年、按种、网格及距离约束等实际策略。说明保留去重行为，不因简化标题误删方法。
- **文件：**`article/si.tex`；必要时 `article/bib.bib`。
- **验收：**论文方法与项目实际使用分清；不能把网格内距离阈值写成全域保证；未新增虚构阈值或结果。

- **执行记录：**只读核对 `datapreparation/step8_spThin.R`、[spThin 原论文](https://www.andersonlab.ccny.cuny.edu/_files/ugd/e41566_29b91b1989ec431f8edb8f6c992c0d46.pdf)和 [CRAN 官方手册](https://cran.r-project.org/web/packages/spThin/spThin.pdf)；出版方核对既有书目一致，Crossref 本次尝试工具错误，无新增文献。三轮指定模型重写，说明坐标组合去重、按年选择高记录量物种、同年同种同网格内 10 m 及重复结果择多。独立验收要求澄清截断仅用于去重组合、距离稀疏化仍使用原始坐标，第三轮执行者定点修正后通过；`git diff --check` 通过。实际逐年截断精度、选择比例、网格、距离、重复和随机设置、执行状态及数量仍待日志核实。

### T15 — 分开卫星嵌入与辅助数据（原 22）

- [x] 完成并验收。
- **问题：**嵌入与土地覆盖等数据混在一个处理标题和段落中。
- **处理：**移除合并的 Satellite embedding and auxiliary data processing 容器，拟将 Google Satellite Embedding 与各具体辅助数据分别设为 Supporting Information 下的平级 subsection，用数据名称命名，分别说明获取和处理。例如嵌入、土地覆盖产品、Natural Earth 陆地数据各成一部分，正式数据名称按来源核实。土地覆盖对齐用途保持清楚。临时保留原 Feature extraction、Ecoregion association and boundary preparation 内容块供 T16/T17 逐项删除，可暂设为平级 subsection 以保持中间版本层级清楚，不提前删其内容。
- **文件：**`article/si.tex`；必要时 `article/bib.bib`。
- **验收：**数据来源不再混写；标题使用名称而非长流程短语；T16/T17 待删除块仍能明确定位；不将后来应删除的细节另写一份保留下来。

- **执行记录：**按来源将原句迁入三个平级数据小节，拆分对应 TODO，保留特征提取与生态区处理块；同步 Main 两处与 SI 一处直接引用。名称经 [Google 官方目录](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL)、[土地覆盖官方登记](https://registry.opendata.aws/io-lulc/)及 [Natural Earth 产品页](https://www.naturalearthdata.com/downloads/110m-physical-vectors/110m-land/)核对，无新书目。调度和独立验收确认参数、用途、引用与格式通过，`git diff --check` 通过。获取状态、年度覆盖、空间元数据和研究边界仍待核实。

### T16 — 删除 Feature Extraction（原 23）

- [x] 完成并验收。
- **问题：**用户不需要 SI 中这一独立内容块。
- **处理：**整块删除 Feature extraction 的标题、正文及仅属于该块的注释，处理指向它的失效引用。
- **文件：**`article/si.tex`；必要的引用修正可涉及 `article/main.tex`。
- **验收：**块内容已删除，不以改名方式保留；不影响其他数据小节。

- **执行记录：**删除 SI 特征提取标题、正文与专属 TODO，Main 仅删除相应指引。调度及独立验收确认未迁移或复制被删块、其他数据小节未改动，无旧引用残留，`git diff --check` 通过。无新增引文或研究事实，本项无新增信息缺口。

### T17 — 删除生态区关联与边界准备块（原 24）

- [x] 完成并验收。
- **问题：**Ecoregion association and boundary preparation 与正文已有说明重复。
- **处理：**整块删除该标题、正文和专属注释，修正指向它的引用；保留其他位置独立需要的数据来源介绍及数据划分中的生态区策略。
- **文件：**`article/si.tex`；必要的引用修正可涉及 `article/main.tex`。
- **验收：**目标块删除；空间划分实际规则未被误删；引用不指向已删除内容。

- **执行记录：**删除 SI 生态区准备块及专属注释，Main 仅清除相应指引，保留生态区用途和空间划分策略。调度与独立验收确认无复制迁移、误删或旧引用残留，`git diff --check` 通过。未新增引文；来源、边界一致性和处理结果缺口仍由其他位置 TODO 承接。

### T18 — Data Partitioning（原 25）

- [x] 完成并验收。
- **问题：**空间划分分成网格、测试折与样本支持等多个小节，层级过细。
- **处理：**采用简短标题 `Data Partitioning`，降为 subsection；将 Spatial grids and ecoregion assignment、Test holdout and spatial folds、Sample support 合成连续自然段，取消下级标题。保留现有策略和缺失支持量的 TODO，不重新设计实验。
- **文件：**`article/si.tex`；必要的引用修正可涉及 `article/main.tex`。
- **验收：**下方无子标题；网格、生态区、测试留出、11 折分工、样本支持和信息缺口均有承接。

- **执行记录：**改为 Data Partitioning 平级小节，取消三个下级标题，原正文与参数完整保留，将三组 TODO 集中标题下并修正 Main 直接引用。调度及独立验收确认规则、分折、样本支持与格式通过，`git diff --check` 通过，无新增引文。实际划分、非空折、类别支持和各子集逐类逐年样本量仍待核实。

## 6. SI：模型与评价

### T19 — Model Training 与 Candidate Models（原 26、27、28）

- [x] 完成并验收。
- **问题：**训练与蒸馏合并，候选介绍与训练设置混合，袋装和集成公式冗余。
- **处理：**拆成平级的 Model Training、Model Distillation（均为 SI 的 subsection）。Model Training 内以 Candidate Models 与 Training 两个 subsubsection 分开模型介绍和训练过程，避免 and 拼接。删除“该集成深度学习模型使用AutoGluon包实现。”；删除空间袋装均值和跨候选加权集成公式，以文字保留逻辑并清理专属符号。将原模型选择/教师构建、Student distillation and deployment 两块整体归入新 Model Distillation 容器，原下级标题暂留供 T20 处理。
- **文件：**`article/si.tex`；必要的引用修正可涉及 `article/main.tex`。
- **验收：**训练与蒸馏已分开；候选与训练各自成节；两类训练公式删除，候选模型自身原理公式保留；模型选择和蒸馏内容完整迁移，无丢失或复制残留。

- **执行记录：**拆分 SI 训练与蒸馏，分开候选原理及训练过程；删除指定 AutoGluon 句和两条训练集成公式，保留四模型五个原理公式与符号。Training 经过三轮指定模型完整重写，保留均值、非负归一权重、分折和资源逻辑；教师选择与学生块完整迁移，Main 修正直接引用。调度和独立验收通过，`git diff --check` 通过，无新增引文。候选成功训练、样本覆盖、融合成员权重、教师处理及蒸馏部署状态仍待核实。

### T20 — Model Distillation 整合（原 26、29、30）

- [x] 完成并验收。
- **问题：**教师选择与学生训练分散在下级标题中，蒸馏公式不需要保留。
- **处理：**在 Model Distillation 下合并模型选择、保留与教师构建，以及学生蒸馏和部署相关内容；取消原两个下级标题。删除软目标/学生概率公式和专属符号解释，以自然段说明；保留实际选择逻辑、教师学生关系及验证分工。
- **文件：**`article/si.tex`；必要的引用修正可涉及 `article/main.tex`。
- **验收：**Model Distillation 下不再有上述子标题或公式；迁移前后的实际训练含义一致；缺少的教师/学生及运行证据仍标为 TODO。

- **执行记录：**三轮指定模型完整重写 Model Distillation 为三个自然段，删除两个子标题、软目标公式及专属符号，保留选择处理、教师训练记录与软目标对应、学生验证及资源预算，并修正后文直接引用。调度和独立验收确认方法含义、四条 TODO、引用及格式通过，`git diff --check` 通过，无新增文献。教师与重拟合结果、学生结构优化设置、训练部署状态及类别支持仍待核实。

### T21 — 删除 SI 年度制图，迁移置信度（原 31）

- [x] 完成并验收。
- **问题：**年度制图块不再保留，置信度需要与评价归并。
- **处理：**先把 Prediction confidence specification 的有效内容与待定指标事项移入现有评价部分；然后删除 Annual Mapping 总标题、Annual inputs and pixel inference、Class assignment and valid coverage 的全部内容和专属公式/注释，以及旧置信度标题。不擅自选定置信度指标。
- **文件：**`article/si.tex`；必要的引用修正可涉及 `article/main.tex`。
- **验收：**年度制图块全部删除；置信度事项在评价部分存在；不存在丢失或旧标题空壳。

- **执行记录：**先迁移置信度 TODO 至 SI 评价部分，再删除年度制图总块及专属公式、正文和注释；Main 同步更新指引。调度与独立验收确认无丢失、空壳和提前修改评价内容，`git diff --check` 通过。无新增引用。置信度指标、统计单位、计算方法及空间用途仍待确定。

### T22 — Model Evaluation 与 Classification Metrics（原 32、33）

- [x] 完成并验收。
- **问题：**评价标题冗长，参考观测说明块需删除，分类指标混入吞吐量。
- **处理：**评价部分改为 `Model Evaluation` 并设为 SI 的 subsection；整块删除 Reference observations and evaluation groups。指标小节改为 `Classification Metrics`，作为 subsubsection，保留分类指标公式。删除吞吐量公式、说明和计时小节引用，不迁往其他位置。承接 T21 的置信度说明，作为 Model Evaluation 的自然段及 TODO，不恢复旧置信度标题。现存产品比较、模型比较和资源报告块保留内容至 T23/T24，必要时同步调整层级。
- **文件：**`article/si.tex`；必要的引用修正可涉及 `article/main.tex`。
- **验收：**标题和层级一致；分类指标公式保留；吞吐量已删除；没有悬空变量，必要时在指标段内保留精简数学定义；置信度未丢失；不提前删 T23/T24 的内容。

- **执行记录：**统一评价和指标标题层级，删除参考观测块，将必要类别集合与背景类定义移入指标段，保留五组分类公式与边界处理，删除吞吐量公式、专属变量和失效指引。置信度 TODO 保留，后续三比较块暂留且同步层级；修正 Main/SI 直接引用。调度与独立验收确认符号、引用、范围及格式通过，`git diff --check` 通过，无新增引文。置信度、分类结果及平衡准确率采用决定仍待补充。

### T23 — 删除 SI 产品比较（原 34）

- [x] 完成并验收。
- **问题：**产品比较已在 Main 中存在，SI 无需重复。
- **处理：**整块删除 Comparison with other distribution products，不在 SI 补写替代内容。Main 的相应比较内容保留，只清除对已删 SI 部分的指引。
- **文件：**`article/si.tex`、`article/main.tex`（仅相关引用修正）。
- **验收：**SI 不再有产品比较块；Main 的比较内容仍在；不再留下“等待用户提供 SI 产品比较方案”的事项。

- **执行记录：**删除 SI 产品比较标题、正文及专属 TODO，Main 仅清除失效指引，保留比较正文和协议待补项。调度与独立验收确认无替代迁移、误删或等待 SI 方案事项，`git diff --check` 通过。无新增引文；参考产品选择与比较协议仍待落实，由 Main TODO 承接。

### T24 — 删除 SI 模型比较与计时资源报告（原 35）

- [x] 完成并验收。
- **问题：**SI 的两块比较/效率说明不再需要。
- **处理：**整块删除 Model comparisons and deployment preparation、Inference timing and resource reporting，清理仅属于两块的注释及失效引用。Main 已要求保留的模型比较和效率内容保持原有范围，不迁入更多已删 SI 细节。
- **文件：**`article/si.tex`、`article/main.tex`（仅相关引用修正）。
- **验收：**两个块消失；Main 的相关内容未误删；无旧标题引用残留。

- **执行记录：**删除 SI 模型比较和计时资源报告两块及专属注释，Main 只清除失效计时指引，保留既有比较和效率内容。调度与独立验收确认无复制迁移、旧引用或误删，SI 图表和参考文献标题完整，`git diff --check` 通过。无新增引文；实际模型对照、评价与资源测量方法结果仍待落实，由 Main TODO 承接。

## 7. 最终核对

### T25 — 全文一致性验收与清单收尾（新增整体验收项）

- [ ] 完成并验收。
- **问题：**分步改名和删除可能留下跨节引用、注释或术语不一致。
- **处理：**在 T01–T24 逐项提交后，由独立验收 subagent 核对 Main/SI 整体层级、所有改名/删除目标、交叉引用、引文键、正文和中文写作注释的一致性。仅修复本轮改动引起的遗漏；存在实质性正文问题时交执行 subagent 修正。整理已完成项、残留研究信息缺口与证据核查记录。
- **文件：**默认仅 `article/TODO.md`；发现本轮遗漏时允许精确修正 `article/main.tex`、`article/si.tex`、`article/bib.bib`。
- **验收：**全部 24 项提交可追踪；本清单各项记录齐全；SI 保留 Supporting Information Figures、Supporting Information Tables；未修改 AGENTS/业务代码，未编译、未跑实验；主工作区 main 停留于基线；最终工作树干净。将验收结论和必要修正作为 T25 独立提交。

## 8. 原 35 条记录对应关系

| 原编号 | 新执行项 | 保留的决定 |
| --- | --- | --- |
| 1、2、3 | T01 | 研究区精简、目标植物概括、使用已提供参考文献 |
| 4 | T02 | 数据标题与辅助数据分段 |
| 5、6 | T03 | 数据整合归属、空间划分动机与 journal-filter |
| 7、8 | T04 | Main 两段模型说明、方法文献例外 |
| 9、10 | T05 | Main 年度块删除、评价与置信度整合、保留比较 |
| 11 | T06 | Results 取消 subsubsection |
| 12、13、14、15、16 | T07–T09 | Discussion 三部分、已定标题、局限归属 |
| 17 | T10 | SI 数据收集层级方案 A |
| 18 | T11 | GBIF 数据名称标题 |
| 19 | T12 | 学名与生活型分开 |
| 20 | T13 | 数据清洗，核查 R 包与官方文档 |
| 21 | T14 | 稀疏化命名与方法核查 |
| 22 | T15 | 嵌入与辅助数据分别说明 |
| 23 | T16 | 删除特征提取块 |
| 24 | T17 | 删除生态区关联与边界准备块 |
| 25 | T18 | Data Partitioning，无下级标题 |
| 26、27、28 | T19 | SI 训练蒸馏拆分、候选训练拆分、删除训练公式 |
| 26、29、30 | T20 | 教师选择与蒸馏合并、删除蒸馏公式 |
| 31 | T21 | 年度块删除，置信度迁移 |
| 32、33 | T22 | 评价标题、分类指标、删除吞吐量 |
| 34 | T23 | SI 产品比较直接删除，Main 保留 |
| 35 | T24 | 删除 SI 模型比较与计时资源块 |
| 整体验收 | T25 | 全文一致性核对与完成记录 |

## 9. 当前状态

- 执行进度：T01–T24 已完成并通过独立验收；T25 待执行。
- Git：main 基线为 `fda4ad7`；修订分支为 `codex/article-todo-revision`，worktree 为主工作区下 `.worktree/article-todo-revision/`。main 停留于基线，不承接修订。
- 下一步：提交 T24 后开始 T25，继续逐项串行执行、独立验收和提交。
