%% setting the SLM
correction=double(imread('F:\SLM-x13138-05\deformation_correction_pattern\CAL_LSH0801946_400nm.bmp')); % Load correction pattern for your wavelength. change directory if needed

%%  linear 
% phase = 2*pi*rand(size(correction)); % phase mask to apply
m = 2; 
x = linspace(1, m*pi, size(correction, 2));
y = linspace(0, m*pi, size(correction, 1));
[X, Y] = meshgrid(x,y); 
phase = X; 

init_fig=1;
put_phase_SLM_5(phase,correction,init_fig) %applying the mask
pause(0.5) %wait for the phase on the SLM to stabilize. not too important, but it's good practice to put puases here and there if you don't really care about speed
% just to make sure everything stabalizes

%% setting mako camera
%{
camera_num = 1; %depends on which camera you use. see inside Set_mako_camera function how to find out which one
exp_time = 50; %exposure time in microsec
[ src,vid ] = Set_mako_camera(exp_time,camera_num);
ROI=[352,406,16,8];% Reigon of interest (see imaqtool)- example, you don't really need to set an ROI for your measurements. 
% when you want to measure at high frame rate it helps to reduce the amount
% of data sent from the camera
vid.ROIPosition = ROI; % Setting the region of interest to avoid sending the entire picture every time (which might cause craches)

triggerconfig(vid,'manual')
start(vid)

%%  get an image
img = double(getsnapshot(vid));


%% closing at the end
stop(vid)
%}