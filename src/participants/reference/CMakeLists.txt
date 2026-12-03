add_library(nexora_participants_reference STATIC Participant.cpp)
target_link_libraries(nexora_participants_reference PUBLIC
    nexora::participant_api nexora_methods_reference nexora::data
    PRIVATE nexora_solver_errors)
