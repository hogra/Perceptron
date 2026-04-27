file(REMOVE_RECURSE
  "CMakeFiles/your_target.dir/src/main.cpp.obj"
  "libyour_target.dll.a"
  "your_target.exe"
  "your_target.exe.manifest"
  "your_target.pdb"
)

# Per-language clean rules from dependency scanning.
foreach(lang CXX)
  include(CMakeFiles/your_target.dir/cmake_clean_${lang}.cmake OPTIONAL)
endforeach()
