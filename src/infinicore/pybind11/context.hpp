#pragma once

#include <pybind11/pybind11.h>

#include "infinicore.hpp"

namespace py = pybind11;

namespace infinicore::context {

inline void bind(py::module &m) {
    // Device management
    m.def("get_device", &getDevice, "Get the current active device");
    m.def("get_device_count", &getDeviceCount,
          "Get the number of available devices of a specific type",
          py::arg("device_type"));
    m.def("set_device", &setDevice,
          "Set the current active device",
          py::arg("device"));

    // Stream and handle management
    m.def("get_stream", &getStream, "Get the current stream");

    // Synchronization
    m.def("sync_stream", &syncStream, "Synchronize the current stream");
    m.def("sync_device", &syncDevice, "Synchronize the current device");
    m.def("trim_memory", [](Device device) {
        const auto previous = getDevice();
        setDevice(device);
        try {
            syncStream();
            trimMemory();
        } catch (...) {
            setDevice(previous);
            throw;
        }
        setDevice(previous);
    }, py::arg("device"), "Wait for the device stream and release unused, unpinned allocation blocks");

    // Graph
    m.def("is_graph_recording", &isGraphRecording, "Check if graph recording is turned on");
    m.def("start_graph_recording", &startGraphRecording, "Start graph recording");
    m.def("stop_graph_recording", &stopGraphRecording, "Stop graph recording and return the graph");
}

} // namespace infinicore::context
