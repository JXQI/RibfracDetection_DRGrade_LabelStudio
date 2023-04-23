from importlib import import_module
import os.path as osp
import sys
from addict import Dict

class Config:
    def __init__(self, filename):
        self.filename = filename
        self.cfg = self._file2dict()
    def _file2dict(self):
        filename = osp.abspath(osp.expanduser(self.filename))
        filepath = osp.dirname(filename)
        basename = osp.basename(filename).split(".")[0]

        fileExtname = osp.splitext(filename)[1]
        if fileExtname not in ['.py']:
            raise IOError('Only py type are supported now!')
        if filename.endswith(".py"):
            sys.path.insert(0, filepath)
            mod = import_module(basename)
            sys.path.pop(0)
            cfg_dict = {
                name: value
                for name, value in mod.__dict__.items()
                if not name.startswith('__')
            }
            # delete imported module
            del sys.modules[basename]
        cfg_dict = Dict(cfg_dict)
        return cfg_dict

if __name__=="__main__":
    file = "../configs/resnet50_vit.py"
    Config = Config(file)
