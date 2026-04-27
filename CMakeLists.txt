cmake_minimum_required(VERSION 3.10)
project(NeuralNetworkProject)

# Устанавливаем стандарт C++ (можно изменить на нужный вам)
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF) # Отключить расширения GNU, если не нужны

# Включаем все предупреждения компилятора
if(MSVC)
    add_compile_options(/W4)
else()
    add_compile_options(-Wall -Wextra -pedantic)
endif()

# Исходные файлы
set(SOURCES
        src/DataLoader.cpp
        src/NeuralNetwork.cpp
        src/Trainer.cpp
        src/main.cpp
        )

# Заголовочные файлы
set(HEADERS
        include/DataLoader.h
        include/NeuralNetwork.h
        include/Trainer.h
        include/DataLoader.h src/DataLoader.cpp include/NeuralNetwork.h src/NeuralNetwork.cpp include/Trainer.h src/Trainer.cpp include/Layer.h src/Layer.cpp include/ActivationFunctions.h)

# Вручную укажите путь к Eigen
set(EIGEN3_INCLUDE_DIR "eigen-3.4.0")
include_directories(${EIGEN3_INCLUDE_DIR})

# Ваш исполняемый файл
add_executable(your_target src/main.cpp)
add_executable(neural_net ${SOURCES} ${HEADERS})

# Указываем где искать заголовочные файлы
target_include_directories(neural_net PRIVATE include)

# Для Windows: отключаем некоторые специфические предупреждения
if(MSVC)
    target_compile_definitions(neural_net PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

# Копирование файла данных в выходную директорию
add_custom_command(TARGET neural_net POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${CMAKE_SOURCE_DIR}/data
        $<TARGET_FILE_DIR:neural_net>/data
        COMMENT "Copying data files to output directory"
        )