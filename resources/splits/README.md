# 📄 TKH and MTH page lists

The four lists specify the original train and test filenames for TKH and MTH.
They preserve the test membership used by the authors. They do not establish
book-level independence.

`kesar prepare` checks that the lists cover the input images, removes training
duplicates of test pages and takes validation pages from the remaining training
set. GBACHD uses the separate train and test archives from its provider.
See the [data notes](../../docs/DATA.md) for split sizes and exclusions.
