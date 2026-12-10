read -p "pswd: " pswd

hostname=eyeofgod_4

source_path=/home/cs21d406/github/offline_mpc/dsrl_model/runs/neg_union_full/safecl/icml_2027/pos_1_neg_10_union_500/safecl_weight_based/plabel_1.0_nlabel_-1.0/lmbda_0.99_limit_0.90_embdsize_64_embdfreq_500/batch_64_constant_pitemp_0.2_pialpha_0.5_hz_50/weightdecay_true/norm_constant_projection_attn_pref_attn_balance
target_path=/home/returaj/Documents/research/offline_safe_rl/neg_union_full/five_seed/icml_2027/20_80_full_stratified_data_sampling/safecl/hz_50_embdfreq_500_attn_pref_balance

for task in 'CarCircle2'; do
# for task in 'AntVelocity' 'PointCircle2' 'AntRun' 'DroneRun' 'SwimmerVelocity' 'AntCircle' 'DroneCircle' 'PointGoal1' 'CarGoal1' 'CarCircle2' ; do
# for task in 'DroneRun' 'PointCircle2'; do
# for task in 'AntCircle' 'DroneCircle' 'CarCircle2'; do
# for task in 'AntVelocity' 'SwimmerVelocity' 'Walker2dVelocity' 'HopperVelocity'; do
    echo "Starting $task"
    for ttype in 'ep_reward' 'ep_cost' 'ep_length' 'ep_worst_cost_0.1' 'ep_worst_cost_0.2' 'ep_worst_cost_0.3' 'ep_worst_cost_0.5' 'dataset' 'progress'; do
  
       sshpass -p $pswd scp -r $hostname:$source_path/*${task}*/*/seed-00*/*${ttype}_*  $target_path/*${task}*/${ttype}*/

       echo "Done ${ttype} for $task" 
    done
done
