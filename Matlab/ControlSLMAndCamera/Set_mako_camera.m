function [ src,vid ] = Set_mako_camera( exp_time_mako,camera_num )
%Use this function at the beggining of the code to initate comunication
%with a mako camera and set her parameters
objects=imaqfind;delete(objects)
% Initialize IMAQ and DAQ Control
if camera_num==1 % to find out which camera, go the imaqtool
vid = videoinput('gentl', 1, 'Mono8');
elseif camera_num==2
vid = videoinput('gentl', 2, 'Mono8');
elseif camera_num==3
    vid = videoinput('gige', 1, 'Mono12');
    
%%    vid = videoinput('gentl', 3, 'Mono8');


else
   msgbox('camera_num should be 1 or 2 or 3')  
end
src = getselectedsource(vid);
if camera_num==1
src.ExposureTime = exp_time_mako; % To change the exp time,use this line
elseif camera_num==2
src.ExposureTime = exp_time_mako; % To change the exp time,use this line
elseif camera_num==3
src.ExposureTimeAbs = exp_time_mako; % To change the exp time,use this line
end
vid.ReturnedColorSpace='grayscale';
end

