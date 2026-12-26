file(GLOB_RECURSE CPPFILES RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} *.cpp)

foreach(CPPFILE ${CPPFILES})
    get_filename_component(CPPNAME ${CPPFILE} NAME_WE)
    add_executable(${CPPNAME} ${CPPFILE})
    target_link_libraries(${CPPNAME} PRIVATE autodiff::autodiff Eigen3::Eigen)
    set_target_properties(${CPPNAME} PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
endforeach()

if(CMAKE_CUDA_COMPILER AND Eigen3_FOUND)
    # Eigen is required by every CUDA example: autodiff's __device__ annotations come from Eigen.
    file(GLOB_RECURSE CUFILES CONFIGURE_DEPENDS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} *.cu)
    foreach(CUFILE ${CUFILES})
        get_filename_component(CUNAME ${CUFILE} NAME_WE)
        set(CUNAME "${CUNAME}-cuda") # avoid clashing with the target of the matching .cpp example
        add_executable(${CUNAME} ${CUFILE})
        target_link_libraries(${CUNAME} PRIVATE autodiff::autodiff Eigen3::Eigen)
        set_target_properties(${CUNAME} PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS OFF)
    endforeach()
endif()
