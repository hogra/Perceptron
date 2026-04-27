#include "DataLoader.h"
#include <fstream>
#include <sstream>
#include <algorithm>
#include <iostream>
#include <stdexcept>

DataLoader::DataLoader(const std::string& filename)
        : filename(filename), data(nullptr), count(0) {}

DataLoader::~DataLoader() {
    delete[] data;
}

bool DataLoader::loadData() {
    std::ifstream file(filename);
    if (!file.is_open()) {
        return false;
    }

    count = 0;
    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty() && line.find("Type") == std::string::npos) {
            count++;
        }
    }

    file.clear();
    file.seekg(0);

    if (count <= 0 || count > MAX_RECORDS) {
        return false;
    }
    data = new EquipmentData[count];
    int index = 0;
    bool first_line = true;

    while (std::getline(file, line) && index < count) {
        if (first_line) {
            first_line = false;
            continue;
        }

        if (line.empty()) continue;

        std::replace(line.begin(), line.end(), ',', '.');
        std::istringstream ss(line);
        std::string cell;

        std::getline(ss, cell, ';');
        data[index].type = cell;

        std::getline(ss, cell, ';');
        data[index].air_temperature = cell.empty() ? 0.0 : std::stod(cell);

        std::getline(ss, cell, ';');
        data[index].process_temperature = cell.empty() ? 0.0 : std::stod(cell);

        std::getline(ss, cell, ';');
        data[index].rotational_speed = cell.empty() ? 0 : std::stoi(cell);

        std::getline(ss, cell, ';');
        data[index].torque = cell.empty() ? 0.0 : std::stod(cell);

        std::getline(ss, cell, ';');
        data[index].tool_wear = cell.empty() ? 0 : std::stoi(cell);

        std::getline(ss, cell, ';');
        data[index].has_failure = (cell.empty() ? 0 : std::stoi(cell)) == 1;

        std::getline(ss, cell, ';');
        data[index].failure_type = cell.empty() ? "No Failure" : cell;

        index++;
    }

    file.close();
    count = index;
    return true;
}

int DataLoader::getCount() const {
    return count;
}

const EquipmentData* DataLoader::getData() const {
    return data;
}
