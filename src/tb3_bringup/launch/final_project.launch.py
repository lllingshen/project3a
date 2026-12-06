"""Explicit four-feature profile. Original demo defaults remain unchanged."""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    defaults=dict(scenario='warehouse_colors',use_rviz='true',use_gazebo_gui='true',
        x_pose='AUTO',y_pose='AUTO',yaw_pose='AUTO',spawn_seed='',evidence_dir='',
        semantic_search_mode='semantic',search_budget_sec='240.0',search_max_attempts='12',
        search_min_explore_sec='10.0',task_wall_budget_sec='420.0',task_answer_budget_sec='60.0',
        task_max_questions='3',task_max_looks='6',semantic_near_distance_m='1.5',
        appearance_model_directory=os.environ.get('DINO_MODEL_DIRECTORY',''))
    args={key:LaunchConfiguration(key) for key in defaults}
    args.update(final_project='true',retained_search='true',localization_mode='depth',
                rgbd_camera='true',startup_scan='false',auto_resume_exploration='false')
    return LaunchDescription([*[DeclareLaunchArgument(k,default_value=v) for k,v in defaults.items()],
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('tb3_bringup'),'launch','locateanything_demo.launch.py')),
            launch_arguments=args.items())])
