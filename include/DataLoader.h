#ifndef DATALOADER_H
#define DATALOADER_H

#include <string>

struct EquipmentData {
    std::string type;
    double air_temperature;
    double process_temperature;
    int rotational_speed;
    double torque;
    int tool_wear;
    bool has_failure;
    std::string failure_type;
};

class DataLoader {
public:
    explicit DataLoader(const std::string& filename);
    ~DataLoader();

    bool loadData();
    int getCount() const;
    const EquipmentData* getData() const;

private:
    std::string filename;
    EquipmentData* data;
    int count;
    static const int MAX_RECORDS = 10000;
};

#endif