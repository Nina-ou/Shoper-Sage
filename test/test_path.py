import os.path
from pathlib import Path

local_file_path = r"D:\user\shoper_project\doc\hak180产品安全手册.pdf"
# bn = os.path.basename(local_file_path)
# print(bn)
local_file_path_obj = Path(local_file_path)
# print(local_file_path_obj.name)
# print(local_file_path_obj.parent)
print(local_file_path_obj.stem)
# print(local_file_path_obj.suffix)