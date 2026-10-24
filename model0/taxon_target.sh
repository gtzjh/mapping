# 多分类目标分类群配置；由 train.sh 加载。
# 学名使用引号，每行一个；使用 # 禁用条目，空清单使用 ()。

# family:
#   - Poaceae
#   - Brassicaceae
#   - Cyperaceae
#   - Asteraceae
#   - Pinaceae

TARGET_GENUS=(
    # TREE
    "Alnus"
    "Betula"
    # "Carpinus"
    # "Quercus"
    # "Castanea"
    "Fagus"       # 这个直接用原始数据做就很高精度，可分性很强
    # "Fraxinus"
    # "Populus"
    # "Juglans"
    # "Platanus"
    # "Broussonetia"
    # "Chamaecyparis"
    # "Cocos"
    # "Coffea"
    # "Cryptomeria"
    # "Cupressus"
    # "Juniperus"
    # "Morus"
    # "Olea"
    # "Ostrya"
    # "Phoenix"
    # "Prunus"
    # "Syringa"
    # "Triplochiton"
    # "Vachellia"
    
    # SHRUB
    # "Corylus"
    # "Ligustrum"
    # "Brassica"
    
    # HERB
    # "Artemisia"
    # "Plantago"
    # "Chenopodium"
    # "Catharanthus"
    # "Ambrosia"
    # "Humulus"
    # "Secale"
    # "Amaranthus"
    # "Anthoxanthum"
    # "Bassia"
    # "Beta"
    # "Cannabis"
    # "Cynodon"
    # "Dactylis"
    # "Glycine"
    # "Helianthus"
    # "Holcus"
    # "Hordeum"
    # "Lolium"
    # "Mercurialis"
    # "Oryza"
    # "Parietaria"
    # "Parthenium"
    # "Paspalum"
    # "Phalaris"
    # "Phleum"
    # "Poa"
    # "Salsola"
    # "Sorghum"
    # "Triticum"
    # "Urochloa"
    # "Zea"
    # "Zoysia"

)
