# LightGCN-PyTorch Gowalla 接入预演（数据不入库）

- 数据来源: gusye1234/LightGCN-PyTorch @947ca2b `data/gowalla/`
  （train.txt / user_list.txt / item_list.txt / s_pre_adj_mat.npz——
  训练实际加载的 D^-1/2·A·D^-1/2 归一化邻接）。
- 预演脚本: `gowalla_rehearsal.py`（--mode native|injected|coo,
  数据文件下载后置于本目录, 详见 runbook §0.6）。
- 结果 JSON: `rehearsal_{native,coo,injected}_fp32.json`（已入库;
  sample 字段仅前 2×4 值, 供跨批次对照）。
- 图元数据: CSR (70839, 70839), nnz 1,620,256, values fp32,
  scipy indptr/indices int32 → torch 构造 int64。
