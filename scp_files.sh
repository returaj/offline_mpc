read -p "pswd: " pswd

hostname=eyeofgod_4

source_path=/home/cs21d406/github/offline_mpc/dsrl_model/runs/neg_union_full/safecl/icml_2027/lfpn/pos_3_neg_20_union_500/safecl_fixed_embdfreq/plabel_1.0_nlabel_-1.0/lmbda_0.99_limit_0.90_embdsize_64_embdfreq_10000/batch_64_traj_rank_pitemp_0.2_pialpha_2.5_hz_50/weightdecay_true/norm_constant_projection_attn_pref_attn_balance_nopos_grad_wrandom_1.0
target_path=/home/returaj/Documents/research/offline_safe_rl/neg_union_full/five_seed/icml_2027/lfpn/pos_3_neg_20_union_500/safecl/traj_rank_prefattn_noposgrad_ulossbalance/hz_50_embdfreq_10k_wrandom_1.0_temp_0.2_alpha_2.5

for task in 'CarCircle2' 'AntRun'; do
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
