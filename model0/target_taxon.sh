# 多分类目标分类群配置；由 run_multiclass_gpu.sh 加载。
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

TARGET_SPECIES=(
    # TREE
    "Alnus glutinosa"
    "Artemisia tridentata"  # WCVP的lifeform分类错误，但先不管
    "Betula pendula"
    "Broussonetia papyrifera"
    "Carpinus betulus"
    "Castanea sativa"
    "Chamaecyparis obtusa"
    "Cocos nucifera"
    "Coffea arabica"
    "Corylus avellana"
    "Cryptomeria japonica"
    "Cupressus sempervirens"
    "Fagus sylvatica"       # 这个直接用原始数据做就很高精度，可分性很强
    "Fraxinus excelsior"
    "Juniperus ashei"
    "Juniperus oxycedrus"   # 效果好
    "Juniperus virginiana"
    "Morus alba"
    "Olea europaea"         # 效果好
    "Ostrya carpinifolia"
    "Phoenix dactylifera"
    "Platanus orientalis"
    "Populus nigra"
    "Prunus persica"
    "Quercus acutissima"
    "Quercus alba"
    "Quercus ilex"
    "Quercus mongolica"
    "Syringa vulgaris"
    "Triplochiton scleroxylon"
    "Vachellia farnesiana"

    # SHRUB
    "Artemisia californica"
    "Artemisia capillaris"
    "Artemisia frigida"
    "Artemisia gmelinii"
    "Catharanthus roseus"
    "Ligustrum vulgare"

    # HERB
    "Amaranthus retroflexus"
    "Ambrosia artemisiifolia"  # 效果好
    "Ambrosia psilostachya"
    "Ambrosia trifida"
    "Anthoxanthum odoratum"
    "Artemisia absinthium"
    "Artemisia annua"
    "Artemisia argyi"
    "Artemisia desertorum"
    "Artemisia ludoviciana"
    "Artemisia ordosica"
    "Artemisia sieversiana"
    "Artemisia vulgaris"
    "Bassia scoparia"
    "Beta vulgaris"
    "Brassica rapa"
    "Cannabis sativa"
    "Chenopodium album"
    "Cynodon dactylon"
    "Dactylis glomerata"
    "Glycine max"
    "Helianthus annuus"
    "Holcus lanatus"
    "Hordeum vulgare"
    "Humulus scandens"
    "Lolium perenne"
    "Mercurialis annua"
    "Oryza sativa"
    "Parietaria judaica"       # 效果好
    "Parietaria officinalis"
    "Parthenium hysterophorus"
    "Paspalum notatum"
    "Phalaris aquatica"
    "Phleum pratense"
    "Plantago lanceolata"
    "Poa pratensis"
    "Salsola kali"
    "Secale cereale"
    "Sorghum halepense"
    "Triticum aestivum"
    "Urochloa mutica"
    "Zea mays"
    "Zoysia matrella"
)
