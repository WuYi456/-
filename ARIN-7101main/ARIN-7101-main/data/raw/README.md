# data/raw

这个目录只在本机存放 torchvision 下载的官方 CIFAR-10。

`.gitignore` 已经排除这里的压缩包和解压批次。不要用 `git add -f` 把 `cifar-10-python.tar.gz` 或 `cifar-10-batches-py/` 加进仓库，也不要把这些文件拷到别的目录再提交。

全体成员共用的是仓库里的 `data/splits/` 索引，不是这里的图像。
