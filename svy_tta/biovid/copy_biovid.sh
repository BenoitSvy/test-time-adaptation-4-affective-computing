# Paths
SRC_BASE="/export/datasets/public/Biovid/sub_red_classes_img"
SOURCE_BASE="/projets/Bsavary/sub_red_classes_img/source"
TARGET_BASE="/projets/Bsavary/sub_red_classes_img/target"


# List of folders for target subjects
TARGET_LIST=(
071309_w_21
073109_w_28
073114_m_25
080314_w_25
081014_w_27 # most easy-to-adapt subject, n5
081609_w_40 # most difficult-to-adapt subject, n6
091809_w_43
100909_w_65
101609_m_36
112009_w_43
)

copy_subfolders() {
    local src_folder="$1"
    local dest_folder="$2"
    mkdir -p "$dest_folder"
    for sub in "$src_folder"/*; do
        name=$(basename "$sub")
        if [[ -d "$sub" && ( "$name" == *BL1* || "$name" == *PA4* ) ]]; then
            cp -r "$sub" "$dest_folder/"
        fi
    done
}

for folder in "${TARGET_LIST[@]}"; do
    copy_subfolders "$SRC_BASE/$folder" "$TARGET_BASE/$folder"
done

for folder in "$SRC_BASE"/*; do
    name=$(basename "$folder")
    if [[ ! " ${TARGET_LIST[@]} " =~ " $name " ]]; then
        copy_subfolders "$folder" "$SOURCE_BASE/$name"
    fi
done

echo "Copying completed."